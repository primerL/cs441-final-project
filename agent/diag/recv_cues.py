"""Offline receiver cues for the probe set: which geometric cues pick the person a gesture is directed at?

One sample = one receiver-graded person receiver of a gesture (sender, receiver time, GT person set); candidates = the
other boxed people in that frame. Cues per candidate (angles in degrees, smaller = more likely):
  et / sw / fa      2D ray elbow->fingertip / shoulder->wrist / elbow->wrist, angle to the candidate's box centre;
                    "_min" = smaller of the two arms, "_act" = the active arm (not hanging, more extended)
  *_span            mean of the cue over the gesture's frames (not only the receiver time)
  head              sender's 2D head direction (ears/eyes -> nose) against the direction to the candidate's head
  look              candidate's head direction against the direction to the sender's head
  a3_* / perp       MoGe-2 3D rays (depth_ray/eval3d.py), where the point maps exist
  dist, size        2D distance to the sender (in frame widths), candidate box height (in frame heights)
Reported: accuracy of each single cue (pick the smallest), and a conditional logit over cue groups with
leave-one-video-out cross-validation. Sender and time come from the reference here (an upper bound on the tool).

Usage: python diag/recv_cues.py [moge_dir]     (run from agent/; moge_dir = point maps from depth_ray/run_moge.py)
"""
import collections
import json
import math
import os
import sys

import numpy as np

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(S, ".."))
from tools import ARMS, HANGING_DEG, KPT_THR, ClipEnv, PoseTable, ray_box  # noqa: E402

BENCH = os.path.join(S, "..", "..", "data", "bench")
MOGE = sys.argv[1] if len(sys.argv) > 1 else None
HEAD = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]
CACHE = os.path.join(S, "recv_cues_samples.json")


def K(kp, n):
    return np.array(kp[n][:2], float) if kp is not None and kp[n][2] >= KPT_THR else None


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def ang(o, u, p):
    c = p - o
    return math.degrees(math.acos(float(np.clip(c @ u / max(np.linalg.norm(c), 1e-6), -1, 1))))


def head(kp):
    """(head centre, 2D facing direction or None)"""
    pts = [K(kp, n) for n in HEAD]
    seen = [p for p in pts if p is not None]
    if not seen:
        return None, None
    nose, ears, eyes = pts[0], [p for p in pts[3:] if p is not None], [p for p in pts[1:3] if p is not None]
    back = np.mean(ears, 0) if ears else np.mean(eyes, 0) if eyes else None
    d = unit(nose - back) if nose is not None and back is not None and np.linalg.norm(nose - back) >= 2 else None
    return np.mean(seen, 0), d


def arms(kp):
    """{side: {ray: (origin, unit dir)}}, active side"""
    out, score = {}, {}
    sw_ = None
    if K(kp, "left_shoulder") is not None and K(kp, "right_shoulder") is not None:
        sw_ = max(np.linalg.norm(K(kp, "left_shoulder") - K(kp, "right_shoulder")), 1.0)
    for side, names in ARMS.items():
        sh, el, wr, tip = (K(kp, n) for n in names)
        r = {}
        if el is not None and wr is not None:
            s0 = tip if tip is not None else wr
            if unit(s0 - el) is not None:
                r["et"] = (s0, unit(s0 - el))
            if unit(wr - el) is not None:
                r["fa"] = (wr, unit(wr - el))
        if sh is not None and wr is not None and unit(wr - sh) is not None:
            r["sw"] = (wr, unit(wr - sh))
        if not r:
            continue
        out[side] = r
        fore = r.get("fa", r.get("sw"))[1]
        hanging = fore[1] >= math.cos(math.radians(HANGING_DEG))
        ext = np.linalg.norm(wr - sh) / sw_ if sh is not None and sw_ else 0.0
        score[side] = (not hanging, ext)
    return out, (max(score, key=score.get) if score else None)


def frame_cues(env, pose, f, who):
    """{candidate: {cue: value}} in annotation frame f, or None if the sender has no box / pose there."""
    bx = env.boxes(f)
    if who not in bx:
        return None
    kp = pose.get(env.v, f, bx[who][1])
    if kp is None:
        return None
    H, W = env.frames[f].shape[:2]
    A, act = arms(kp)
    hc, hd = head(kp)
    sb = bx[who][0]
    sc = np.array([(sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2])
    out = {}
    for q, (b, tid) in bx.items():
        if q == who:
            continue
        c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        d = {"dist": float(np.linalg.norm(c - sc) / W), "size": float((b[3] - b[1]) / H)}
        for ray in ("et", "sw", "fa"):
            vals = {s: ang(*A[s][ray], c) for s in A if ray in A[s]}
            if vals:
                d[ray + "_min"] = min(vals.values())
            if act in vals:
                d[ray + "_act"] = vals[act]
                d[ray + "_hit"] = float(ray_box(A[act][ray][0], A[act][ray][1], b) is not None)
        qk = pose.get(env.v, f, tid)
        qc, qd = head(qk) if qk is not None else (None, None)
        tgt = qc if qc is not None else np.array([c[0], b[1] + 0.15 * (b[3] - b[1])])
        if hc is not None and hd is not None:
            d["head"] = ang(hc, hd, tgt)
        if qc is not None and qd is not None:
            d["look"] = ang(qc, qd, hc if hc is not None else sc)
        out[q] = d
    return out


def lift(P, x, y, r=4, fg=0.5):
    Hh, Ww, _ = P.shape
    x, y = int(round(x)), int(round(y))
    w = P[max(y - r, 0):min(y + r + 1, Hh), max(x - r, 0):min(x + r + 1, Ww)].reshape(-1, 3)
    w = w[np.isfinite(w).all(1)]
    if len(w) == 0:
        return None
    return np.median(w[w[:, 2] <= np.quantile(w[:, 2], fg)], 0)


def cues_3d(env, pose, f, who):
    path = os.path.join(MOGE, f"{env.v}_{f}.npz") if MOGE else ""
    if not os.path.exists(path):
        return {}
    d = np.load(path)
    P = d["points"].astype(np.float32)
    P[~d["mask"]] = np.nan
    bx = env.boxes(f)
    kp = pose.get(env.v, f, bx[who][1])
    out = collections.defaultdict(dict)
    for q, (b, tid) in bx.items():
        if q == who:
            continue
        qc, _ = head(pose.get(env.v, f, tid)) if pose.get(env.v, f, tid) is not None else (None, None)
        t = lift(P, *qc, r=6) if qc is not None else None
        if t is None:
            t = lift(P, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, r=int(max(4, 0.2 * min(b[2] - b[0], b[3] - b[1]))))
        if t is None:
            continue
        for name, (a, e) in {"a3_ew": (1, 2), "a3_sw": (0, 2)}.items():
            best = None
            for side, names in ARMS.items():
                pa, pe = K(kp, names[a]), K(kp, names[e])
                if pa is None or pe is None:
                    continue
                la, le = lift(P, *pa), lift(P, *pe)
                if la is None or le is None or np.linalg.norm(le - la) < 1e-3:
                    continue
                u = (le - la) / np.linalg.norm(le - la)
                v = ang(le, u, t)
                if best is None or v < best[0]:
                    c = t - le
                    best = (v, float(np.linalg.norm(c - (c @ u) * u)) if c @ u > 0 else 5.0)
            if best:
                out[q][name] = best[0]
                if name == "a3_sw":
                    out[q]["perp"] = best[1]
    return out


def build():
    B = json.load(open(os.path.join(BENCH, "probe_l3_v0.json")))["items"]
    pose = PoseTable(os.path.join(BENCH, "probe_pose_v0.npz"))
    samples = []
    for x in B:
        env = None
        for gi, g in enumerate(x["gestures"]):
            for r in g["receivers"]:
                if r["kind"] != "person" or not r["to"] or r.get("at") is None or not g["receiver_required"]:
                    continue
                env = env or ClipEnv(x, pose)
                f = env.frame_at(r["at"])
                now = frame_cues(env, pose, f, g["who"])
                if not now:
                    samples.append({"key": f"{x['id']}/{gi}", "video": x["video"], "gesture": g["gesture"], "to": r["to"], "cands": {}})
                    continue
                span = [c for c in (frame_cues(env, pose, ff, g["who"]) for ff in
                                    range(max(g["frames"][0], env.f0), min(g["frames"][1], env.f1) + 1)) if c]
                for q, d in now.items():
                    for cue in ("et_act", "sw_act", "fa_act", "et_min", "sw_min", "head", "look"):
                        vals = [c[q][cue] for c in span if q in c and cue in c[q]]
                        if vals:
                            d[cue + "_span"] = float(np.mean(vals))
                for q, d3 in cues_3d(env, pose, f, g["who"]).items():
                    now[q].update(d3)
                samples.append({"key": f"{x['id']}/{gi}", "video": x["video"], "gesture": g["gesture"], "to": r["to"], "cands": now})
    json.dump(samples, open(CACHE, "w"))
    return samples


def fit_predict(train, test, feats, l2=1.0, steps=1500, lr=0.2):
    """conditional logit: score = w . z(features); returns the predicted candidate per test sample (None if no candidates)."""
    def table(s):
        qs = sorted(s["cands"])
        X = np.array([[s["cands"][q].get(k, np.nan) for k in feats] for q in qs], float)
        rel = X - np.nanmin(X, 0, keepdims=True) if len(qs) else X      # gap to the best candidate on each cue
        return qs, np.hstack([X, rel])
    T = [(s, *table(s)) for s in train if s["cands"] and set(s["to"]) & set(s["cands"])]
    allX = np.vstack([X for _, _, X in T])
    mu, sd = np.nanmean(allX, 0), np.nanstd(allX, 0) + 1e-6

    def z(X):
        return np.nan_to_num((X - mu) / sd, nan=0.0)
    data = [(z(X), np.array([q in s["to"] for q in qs])) for s, qs, X in T]
    w = np.zeros(allX.shape[1])
    m = v = 0
    for i in range(1, steps + 1):                                         # Adam on the mean negative log-likelihood
        g = l2 * w / len(data)
        for X, y in data:
            p = np.exp(X @ w - (X @ w).max())
            p /= p.sum()
            py = p * y / max((p * y).sum(), 1e-12)
            g += (p - py) @ X / len(data)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** i)) / (np.sqrt(v / (1 - 0.999 ** i)) + 1e-8)
    out = []
    for s in test:
        qs, X = table(s)
        sc = z(X) @ w if qs else []
        out.append([qs[j] for j in np.argsort(-np.asarray(sc))] if qs else [])
    return out


def main():
    S_ = build() if MOGE or not os.path.exists(CACHE) else json.load(open(CACHE))
    n = len(S_)
    usable = [s for s in S_ if s["cands"]]
    print(n, "receivers;", len(usable), "with the sender's pose and at least one other person; chance",
          round(sum(len(set(s["to"]) & set(s["cands"])) / len(s["cands"]) for s in usable) / n, 3))
    print("\nsingle cue (pick the smallest value; a sample without the cue counts as wrong), correct of", n)
    cues = sorted({k for s in usable for d in s["cands"].values() for k in d})
    for k in cues:
        if k in ("size", "et_hit", "sw_hit", "fa_hit"):
            continue
        ok = have = 0
        for s in usable:
            v = {q: d[k] for q, d in s["cands"].items() if k in d}
            if v:
                have += 1
                ok += min(v, key=v.get) in s["to"]
        print(f"  {k:12s} {ok:4d}  ({ok / n:.1%})   has the cue: {have}")
    groups = {
        "2D rays now (et, sw, fa; min arm)": ["et_min", "sw_min", "fa_min"],
        "+ active arm + hit": ["et_min", "sw_min", "fa_min", "et_act", "sw_act", "fa_act", "et_hit", "sw_hit"],
        "+ whole span": ["et_min", "sw_min", "fa_min", "et_act", "sw_act", "fa_act", "et_hit", "sw_hit",
                         "et_act_span", "sw_act_span", "fa_act_span", "et_min_span", "sw_min_span"],
        "+ head / look": ["et_min", "sw_min", "fa_min", "et_act", "sw_act", "fa_act", "et_hit", "sw_hit",
                          "et_act_span", "sw_act_span", "fa_act_span", "et_min_span", "sw_min_span",
                          "head", "look", "head_span", "look_span"],
        "+ dist / size": ["et_min", "sw_min", "fa_min", "et_act", "sw_act", "fa_act", "et_hit", "sw_hit",
                          "et_act_span", "sw_act_span", "fa_act_span", "et_min_span", "sw_min_span",
                          "head", "look", "head_span", "look_span", "dist", "size"],
        "+ 3D (all cues)": ["et_min", "sw_min", "fa_min", "et_act", "sw_act", "fa_act", "et_hit", "sw_hit",
                            "et_act_span", "sw_act_span", "fa_act_span", "et_min_span", "sw_min_span",
                            "head", "look", "head_span", "look_span", "dist", "size", "a3_ew", "a3_sw", "perp"],
        "head / look / dist / size only (no rays)": ["head", "look", "head_span", "look_span", "dist", "size"],
        "all but head / look": ["et_min", "sw_min", "fa_min", "et_act", "sw_act", "fa_act", "et_hit", "sw_hit",
                                "et_act_span", "sw_act_span", "fa_act_span", "et_min_span", "sw_min_span",
                                "dist", "size", "a3_ew", "a3_sw", "perp"],
    }
    videos = sorted({s["video"] for s in S_})
    print("\nconditional logit, leave-one-video-out (", len(videos), "videos ); correct of", n, "| top-2")
    for name, feats in groups.items():
        feats = [k for k in feats if k in cues]
        top1 = top2 = 0
        for v in videos:
            test = [s for s in S_ if s["video"] == v]
            for s, rank in zip(test, fit_predict([s for s in S_ if s["video"] != v], test, feats)):
                top1 += bool(rank) and rank[0] in s["to"]
                top2 += bool(set(rank[:2]) & set(s["to"]))
        print(f"  {name:42s} {top1:4d} ({top1 / n:.1%}) | {top2:4d} ({top2 / n:.1%})")


if __name__ == "__main__":
    main()
