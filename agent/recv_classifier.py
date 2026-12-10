"""Learned receiver classifier from pose cues (CS 441 course project, 2026-12-08): given who gestures and when, rank
the other boxed people by how likely the gesture is directed at them. A conditional logit over per-candidate cues
(the cues of diag/recv_cues.py: 2D arm rays, head directions, distance, size), trained on the original training
videos and tested on the course test set (make_bench_cs441.py), which shares no video with them.

One sample = one gesture (video, sender, first..last frame) with at least one boxed person as labeled receiver.
Candidates = every other person boxed in at least one frame of the gesture. Each cue is computed per frame
(diag/recv_cues.frame_cues) and summarized over the gesture's frames: "<cue>" = mean, and for the ray angles also
"<cue>_best" = the smallest value (the moment the arm points at the candidate most directly). The labels give no
receiver time on the course clips, so the receiver frame is not used on either side. "seen" = share of the gesture's
frames in which the candidate has a box.
Model: score(candidate) = w . z([cues, cues - best candidate's value]); softmax over the candidates of a gesture;
loss = -log(sum of the probabilities of the labeled receivers) + L2. Missing cues are 0 after standardization.
Model selection uses training videos only: sources (video name without its last "_part") are split 80/20 into
fit / validation; the L2 weight is the one with the best validation top-1; the final model is refit on all of them.

Usage (server; run from agent/):
  python recv_classifier.py feats train    -> ../data/bench/recv_feats_train.json   (train_l2_v2.json, data/pose_clean)
  python recv_classifier.py feats cs441    -> ../data/bench/recv_feats_cs441.json   (test_cs441_v0.json, data/pose_clean_cs441)
  python recv_classifier.py fit            -> validation and course-test accuracy per cue group,
                                              ../data/bench/recv_pred_cs441.json (ranked candidates per test gesture)
  python recv_classifier.py rerank <judge_answers_test_cs441_v0_*.json>
      -> answers_test_cs441_v0_<model>+cues.json: the same predicted gestures, each receiver list that names people
         replaced by the classifier's top candidate for that predicted sender and time span; grade with judge_l2.py
"""
import collections
import json
import os
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.simplefilter("ignore", RuntimeWarning)      # all-missing cue columns (nanmin / nanmean of only NaN)

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(S, "..", "gemini"))
D = os.path.join(S, "..", "data")
BENCH = os.path.join(D, "bench")
ROOT = os.path.abspath(os.path.join(S, "..", ".."))
FPS = 5
NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
         "right_elbow", "left_wrist", "right_wrist", "left_forefinger4", "right_forefinger4"]
RAYS = ["et_min", "sw_min", "fa_min", "et_act", "sw_act", "fa_act"]
GROUPS = {                                         # cue groups, each adds to the one before
    "rays": RAYS + [c + "_best" for c in RAYS] + ["et_hit", "sw_hit"],
    "rays+head": RAYS + [c + "_best" for c in RAYS] + ["et_hit", "sw_hit", "head", "look"],
    "rays+head+layout": RAYS + [c + "_best" for c in RAYS] + ["et_hit", "sw_hit", "head", "look", "dist", "size", "seen"],
    "layout only": ["dist", "size", "seen"],
}
L2S = [0.1, 1.0, 10.0, 100.0]


class Shape:
    def __init__(self, h, w):
        self.shape = (h, w, 3)


class Env:
    """what diag/recv_cues.frame_cues needs of one video: boxes(f) -> {P: (box, pose row)}, frames[f].shape, v;
    and the pose table: get(v, f, row) -> {keypoint: (x, y, score)}. A person's pose row is the one whose track box
    is the person's box in that frame (pose k = frame - 1)."""

    def __init__(self, v, boxes, pose_dir, size):
        self.v, self._boxes = v, boxes
        d = np.load(os.path.join(pose_dir, f"{v}.npz"))
        names = json.loads(str(d["meta"]))["keypoint_names"]
        idx = [names.index(n) for n in NAMES]
        self.kpts, self.scores = d["kpts"][:, idx], d["scores"][:, idx].astype(np.float32)
        self.rows = collections.defaultdict(list)
        for i, (k, b) in enumerate(zip(d["k"], d["bbox"])):
            self.rows[int(k)].append((b, i))
        self.frames = collections.defaultdict(lambda: Shape(size[1], size[0]))

    def boxes(self, f):
        out = {}
        for p, b in self._boxes(f).items():
            if not p.startswith("P"):
                continue
            best = min(self.rows.get(f - 1, []), key=lambda r: np.abs(r[0] - b).max(), default=None)
            out[p] = (b, best[1] if best is not None and np.abs(best[0] - b).max() < 2 else None)
        return out

    def get(self, v, f, row):
        if row is None:
            return None
        return {n: (*self.kpts[row, j], self.scores[row, j]) for j, n in enumerate(NAMES)}


def features(env, who, f0, f1):
    """{candidate: {feature: value}} for a gesture of `who` over frames f0..f1 ({} if the sender never has a pose)"""
    from diag.recv_cues import frame_cues
    per, seen, n = collections.defaultdict(lambda: collections.defaultdict(list)), collections.Counter(), f1 - f0 + 1
    for f in range(f0, f1 + 1):
        for q in env.boxes(f):
            seen[q] += q != who
        for q, d in (frame_cues(env, env, f, who) or {}).items():
            for k, x in d.items():
                per[q][k].append(x)
    out = {}
    for q, d in per.items():
        o = {k: float(np.mean(x)) for k, x in d.items()}
        o.update({k + "_best": float(np.min(d[k])) for k in RAYS if k in d})
        o["seen"] = seen[q] / n
        out[q] = o
    return out


def video_samples(job):
    side, v, gs = job
    try:
        if side == "train":
            from gt_vs_video import boxes_fn
            bf = boxes_fn(v)
            env = Env(v, lambda f: {p: np.array(b, np.float32) for p, b in bf(f).items()},
                      os.path.join(D, "pose_clean"), (640, 360))
        else:
            import imageio.v2 as iio
            tr = json.load(open(os.path.join(BENCH, "test_cs441_v0_tracks.json")))[v]
            by = collections.defaultdict(dict)
            for p, rows in tr.items():
                for f, *b in rows:
                    by[f][p] = np.array(b, np.float32)
            r = iio.get_reader(os.path.join(ROOT, "expansion", "video_5fps", f"{v}.mp4"), format="ffmpeg")
            size = r.get_meta_data()["size"]
            r.close()
            env = Env(v, lambda f: by.get(f, {}), os.path.join(D, "pose_clean_cs441"), size)
    except FileNotFoundError as e:
        return [dict(g, video=v, cands={}, error=str(e)[-80:]) for g in gs]
    return [dict(g, video=v, cands=features(env, g["who"], *g["frames"])) for g in gs]


def feats(side):
    by = collections.defaultdict(list)
    if side == "train":
        for x in json.load(open(os.path.join(BENCH, "train_l2_v2.json")))["items"]:
            for gi, g in enumerate(x["gestures"]):
                to = sorted({q for r in g["receivers"] if r["kind"] == "person" for q in r["to"]})
                if g["receiver_required"] and to:
                    by[x["video"]].append({"key": f"{x['id']}/{gi}", "who": g["who"], "gesture": g["gesture"],
                                           "frames": g["frames"], "to": to})
    else:
        for x in json.load(open(os.path.join(BENCH, "test_cs441_v0.json")))["items"]:
            for gi, g in enumerate(x["gestures"]):
                by[x["video"]].append({"key": f"{x['id']}/{gi}", "who": g["who"], "gesture": g["gesture"],
                                       "frames": g["frames"], "to": g["to"], "graded": g["receiver_required"]})
    out = []
    with ProcessPoolExecutor(24) as ex:
        for k, ss in enumerate(ex.map(video_samples, [(side, v, gs) for v, gs in sorted(by.items())])):
            out += ss
            print(k + 1, "/", len(by), ss[0]["video"], len(ss), ss[0].get("error", ""), flush=True)
    json.dump(out, open(os.path.join(BENCH, f"recv_feats_{side}.json"), "w"))
    print(len(out), "gestures;", sum(bool(s["cands"]) for s in out), "with the sender's pose and another person;",
          sum(bool(set(s["to"]) & set(s["cands"])) for s in out), "with a labeled receiver among the candidates")


# ---- model
def tensor(samples, cues):
    C = max(len(s["cands"]) for s in samples)
    X = np.full((len(samples), C, len(cues)), np.nan)
    M = np.zeros((len(samples), C), bool)
    Y = np.zeros((len(samples), C), bool)
    names = []
    for i, s in enumerate(samples):
        qs = sorted(s["cands"])
        names.append(qs)
        for j, q in enumerate(qs):
            X[i, j] = [s["cands"][q].get(k, np.nan) for k in cues]
            M[i, j], Y[i, j] = True, q in s.get("to", ())
    with np.errstate(all="ignore"):
        rel = X - np.nanmin(np.where(M[..., None], X, np.nan), 1, keepdims=True)   # gap to the best candidate per cue
    return np.concatenate([X, rel], 2), M, Y, names


def fit(samples, cues, l2, steps=800, lr=0.1):
    use = [s for s in samples if set(s["to"]) & set(s["cands"])]
    X, M, Y, _ = tensor(use, cues)
    mu, sd = np.nanmean(X[M], 0), np.nanstd(X[M], 0) + 1e-6
    Z = np.nan_to_num((X - mu) / sd)
    w = np.zeros(Z.shape[2])
    m = v = 0
    for i in range(1, steps + 1):                 # Adam, full batch
        sc = np.where(M, Z @ w, -1e9)
        p = np.exp(sc - sc.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        py = p * Y
        py /= py.sum(1, keepdims=True)
        g = ((p - py)[..., None] * Z).sum((0, 1)) / len(use) + l2 * w / len(use)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** i)) / (np.sqrt(v / (1 - 0.999 ** i)) + 1e-8)
    return {"cues": cues, "w": w, "mu": mu, "sd": sd}


def rank(model, samples):
    """per sample: candidates from most to least likely, with scores ([] when it has no candidates)"""
    out = [[] for _ in samples]
    idx = [i for i, s in enumerate(samples) if s["cands"]]
    if idx:
        X, M, _, names = tensor([samples[i] for i in idx], model["cues"])
        sc = np.nan_to_num((X - model["mu"]) / model["sd"]) @ model["w"]
        for i, row, qs in zip(idx, sc, names):
            out[i] = sorted(zip(qs, (float(x) for x in row[:len(qs)])), key=lambda t: -t[1])
    return out


def top1(model, samples):
    """labeled receivers among the candidates or not: every sample counts (no candidates = wrong)"""
    return sum(bool(r) and r[0][0] in s["to"] for r, s in zip(rank(model, samples), samples))


def rule(samples, cue):
    return sum(bool(v) and min(v, key=v.get) in s["to"]
               for s in samples for v in [{q: d[cue] for q, d in s["cands"].items() if cue in d}])


def main_fit():
    train = json.load(open(os.path.join(BENCH, "recv_feats_train.json")))
    test_all = json.load(open(os.path.join(BENCH, "recv_feats_cs441.json")))
    test = [s for s in test_all if s["graded"] and any(q.startswith("P") for q in s["to"])]
    src = sorted({s["video"].rsplit("_", 1)[0] for s in train})
    random.Random(0).shuffle(src)
    val_src = set(src[:len(src) // 5])
    tr = [s for s in train if s["video"].rsplit("_", 1)[0] not in val_src]
    va = [s for s in train if s["video"].rsplit("_", 1)[0] in val_src]
    chance = lambda ss: sum(len(set(s["to"]) & set(s["cands"])) / len(s["cands"]) for s in ss if s["cands"]) / len(ss)
    print(f"train gestures {len(train)} ({len(src)} sources): fit {len(tr)}, validation {len(va)} ({len(val_src)} sources)")
    print(f"course test: {len(test)} graded gestures with a person receiver, {len({s['video'] for s in test})} videos")
    print(f"chance (uniform over candidates): validation {chance(va):.3f}, test {chance(test):.3f}")
    print("no pose / no other person:", sum(not s["cands"] for s in va), "of validation,", sum(not s["cands"] for s in test), "of test")
    print("\nrules (no training), top-1: validation | test")
    for cue in ("et_min", "et_min_best", "sw_min", "head", "dist"):
        print(f"  smallest {cue:12s} {rule(va, cue) / len(va):.3f} | {rule(test, cue) / len(test):.3f}")
    print("\nconditional logit, top-1: validation per L2 weight -> chosen | test (refit on all training gestures)")
    report, final = {}, None
    for name, cues in GROUPS.items():
        accs = {l2: top1(fit(tr, cues, l2), va) / len(va) for l2 in L2S}
        best = max(accs, key=accs.get)
        model = fit(train, cues, best)
        acc = top1(model, test) / len(test)
        report[name] = {"validation": accs, "l2": best, "test": acc}
        print(f"  {name:18s} " + " ".join(f"{l2:g}:{a:.3f}" for l2, a in accs.items()) + f" -> {best:g} | {acc:.3f}")
        if final is None or accs[best] > final[0]:
            final = (accs[best], name, model)
    _, name, model = final                         # the group with the best validation accuracy
    ranks = rank(model, test_all)
    hit = [bool(r) and r[0][0] in s["to"] for r, s in zip(ranks, test_all)]
    json.dump({"model": name, "l2": report[name]["l2"], "cues": model["cues"], "w": model["w"].tolist(),
               "mu": model["mu"].tolist(), "sd": model["sd"].tolist(), "report": report,
               "items": [{"key": s["key"], "video": s["video"], "who": s["who"], "gesture": s["gesture"], "to": s["to"],
                          "graded": s["graded"], "rank": r, "top1_in_to": h} for s, r, h in zip(test_all, ranks, hit)]},
              open(os.path.join(BENCH, "recv_pred_cs441.json"), "w"), indent=1)
    print(f"\nchosen on validation: {name}; by gesture on the course test (top-1 among labeled receivers / n):")
    for c in ("pointing", "showing", "giving", "reaching"):
        ss = [h for s, h in zip(test_all, hit) if s in test and s["gesture"] == c]
        print(f"  {c:9s} {sum(ss)}/{len(ss)}")
    one = [h for s, h in zip(test_all, hit) if s in test and len(s["to"]) == 1]
    print(f"  single-receiver gestures (= exact match) {sum(one)}/{len(one)}")


def main_rerank(judge_file):
    """rewrite a model's predicted receivers with the classifier's top candidate (predicted sender and time span)"""
    P = json.load(open(os.path.join(BENCH, "recv_pred_cs441.json")))
    model = {"cues": P["cues"], "w": np.array(P["w"]), "mu": np.array(P["mu"]), "sd": np.array(P["sd"])}
    items = {x["id"]: x for x in json.load(open(os.path.join(BENCH, "test_cs441_v0.json")))["items"]}
    by = collections.defaultdict(list)
    for row in json.load(open(judge_file))["items"]:
        x = items[row["id"]]
        for pi, p in enumerate(row["pred"]):
            if p["who"] and p["start"] is not None and p["end"] is not None and any(str(q).startswith("P") for q in p["to"]):
                a, b = sorted((p["start"], p["end"]))
                f0 = min(max(x["window"][0] + round(a * FPS), x["window"][0]), x["window"][1])
                f1 = min(max(x["window"][0] + round(b * FPS) - 1, f0), x["window"][1])
                by[x["video"]].append({"key": (row["id"], pi), "who": p["who"], "frames": [f0, f1]})
    new = {}
    with ProcessPoolExecutor(24) as ex:
        for ss in ex.map(video_samples, [("cs441", v, gs) for v, gs in sorted(by.items())]):
            for s, r in zip(ss, rank(model, ss)):
                if r:
                    new[tuple(s["key"])] = [r[0][0]]
    out, n = {}, 0
    for row in json.load(open(judge_file))["items"]:
        preds = []
        for pi, p in enumerate(row["pred"]):
            n += (row["id"], pi) in new
            preds.append(dict(p, to=new.get((row["id"], pi), p["to"])))
        out[row["id"]] = json.dumps(preds)
    name = os.path.basename(judge_file).replace("judge_", "").replace(".json", "+cues.json")
    json.dump(out, open(os.path.join(os.path.dirname(judge_file), name), "w"))
    print(os.path.join(os.path.dirname(judge_file), name), "| receivers rewritten:", n)


if __name__ == "__main__":
    if sys.argv[1] == "feats":
        feats(sys.argv[2])
    elif sys.argv[1] == "fit":
        main_fit()
    else:
        main_rerank(sys.argv[2])
