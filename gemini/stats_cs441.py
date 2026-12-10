"""Course-project result tables with significance (CS 441, 2026-12-08), from the judge files of the course test set
(judge_l2.py on test_cs441_v0.json; one judge_answers_test_cs441_v0_<model>.json per model).

Per model:
  triplet P / R / F1   a predicted gesture counts when sender, class, time overlap and receiver are all right
                       (judge "full"; the receiver only where the label grades it), with a 95% interval
  detection F1         sender + class + time overlap only
  receiver accuracy    on detected gestures whose receiver is graded (the proposal's "recipient accuracy given the
                       true sender and gesture")
  gesture accuracy     predictions matched to a labeled gesture by sender and time overlap alone, whatever the class:
                       share with the right class (the proposal's "gesture accuracy")
  camera precision     predicted gestures directed at the camera only: share that is a labeled camera-directed gesture
  empty clips          share of the clips without a gesture that are answered with none
Intervals and tests: clips of one video are not independent, so the bootstrap resamples the 25 videos with
replacement (10,000 times); every model is scored on the same resampled videos (paired). p = two-sided, twice the
share of resamples in which the difference in triplet F1 has the other sign (or is zero).
Receiver, model vs. model+cues (same detections, receivers from the pose-cue classifier): exact McNemar test on the
detected, receiver-graded gestures.
Repeat runs (repeat_cs441.sh: answers named <model>-r2, -r3; the models sample, so a rerun is a new draw): kept out
of the tables above, which show the first run. Their own table gives every run, the mean and the spread, and the
tests are redone on the mean of the runs (same video resamples, triplet F1 averaged over a model's runs).
Receiver-only questions (make_bench_cs441_recv.py, judge_cs441_recv.py: sender, class and time given): accuracy on
the same gestures for every model, interval from the same video bootstrap; against the pose-cue classifier on the
gestures with exactly one person as receiver (exact McNemar test).
Usage: python stats_cs441.py  -> prints the tables, writes ../data/bench/cs441_stats.json
"""
import glob
import json
import os
import re
from math import comb

import numpy as np

S = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(S, "..", "data", "bench")
PRE = "judge_answers_test_cs441_v0_"
B = 10000
rng = np.random.default_rng(0)


def iou(a, b):
    if a["start"] is None or a["end"] is None:
        return 0.0
    s, e = sorted((a["start"], a["end"]))
    if s == e:
        return 1e-6 if b["start"] <= s <= b["end"] else 0.0
    return max(0.0, min(e, b["end"]) - max(s, b["start"])) / (max(e, b["end"]) - min(s, b["start"]))


def class_blind(x, pred, ignored):
    """(matched, same class): predictions paired with labeled gestures by sender and time overlap only"""
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) if i not in ignored
                    for j, r in enumerate(x["reference"]) if p["who"] == r["who"]), reverse=True)
    up, ur, n, ok = set(), set(), 0, 0
    for v, i, j in pairs:
        if v > 0 and i not in up and j not in ur:
            up.add(i), ur.add(j)
            n, ok = n + 1, ok + (pred[i]["gesture"] == x["reference"][j]["gesture"])
    return n, ok


def f1(tp, pred, ref):
    return 2 * tp / np.maximum(pred + ref, 1)


def mcnemar(b, c):
    """exact two-sided p for b vs c discordant pairs"""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


bench = {x["id"]: x for x in json.load(open(os.path.join(BENCH, "test_cs441_v0.json")))["items"]}
videos = sorted({x["video"] for x in bench.values()})
vi = {v: k for k, v in enumerate(videos)}
models, rows = {}, {}
for f in sorted(glob.glob(os.path.join(BENCH, PRE + "*.json"))):
    name = os.path.basename(f)[len(PRE):-5].replace("_nothink", "").replace("_frames5", "")
    J = {r["id"]: r for r in json.load(open(f))["items"]}
    rows[name] = J
    V = np.zeros((len(videos), 4))                 # per video: detected, triplets right, predicted, labeled
    d = dict(recv_n=0, recv_ok=0, gest_n=0, gest_ok=0, cam_pred=0, cam_ok=0, neg=0, neg_ok=0)
    for i, x in bench.items():
        r = J[i]
        ign = set(r["ignored"])
        n_pred = len(r["pred"]) - len(ign)
        V[vi[x["video"]]] += [len(r["matches"]), sum(m["full_ok"] for m in r["matches"]), n_pred, len(x["reference"])]
        for m in r["matches"]:
            if m["to_ok"] is not None:
                d["recv_n"] += 1
                d["recv_ok"] += m["to_ok"]
        n, ok = class_blind(x, r["pred"], ign)
        d["gest_n"], d["gest_ok"] = d["gest_n"] + n, d["gest_ok"] + ok
        hit = {m["pred"]: m for m in r["matches"]}
        for k, p in enumerate(r["pred"]):
            if k not in ign and p["to"] == ["camera"]:
                d["cam_pred"] += 1
                d["cam_ok"] += k in hit and x["reference"][hit[k]["ref"]]["to"] == ["camera"]
        if not x["reference"]:
            d["neg"], d["neg_ok"] = d["neg"] + 1, d["neg_ok"] + (n_pred == 0)
    models[name] = (V, d)

W = rng.multinomial(len(videos), np.ones(len(videos)) / len(videos), size=B)      # (B, videos) resample counts
boot, out = {}, {"videos": len(videos), "clips": len(bench), "resamples": B, "models": {}, "pairs": {}, "cues": {}}
print(f"course test set: {len(bench)} clips, {len(videos)} videos, {int(next(iter(models.values()))[0][:, 3].sum())} labeled gestures\n")
print("| model | detection F1 | triplet P | triplet R | triplet F1 [95% interval] | receiver acc. | gesture acc. | camera precision | empty clips |")
print("|---|---|---|---|---|---|---|---|---|")
ranked = sorted(models, key=lambda m: -f1(*models[m][0].sum(0)[[1, 2, 3]]))
order = [m for m in ranked if not re.search(r"-r\d$", m)]
for m in ranked:
    S_ = W @ models[m][0]
    boot[m] = f1(S_[:, 1], S_[:, 2], S_[:, 3])
for m in order:
    V, d = models[m]
    det, tp, pr, rf = V.sum(0)
    S_ = W @ V
    boot[m] = f1(S_[:, 1], S_[:, 2], S_[:, 3])
    lo, hi = np.percentile(boot[m], [2.5, 97.5])
    o = dict(detection_f1=float(f1(det, pr, rf)), triplet_precision=tp / max(pr, 1), triplet_recall=tp / rf,
             triplet_f1=float(f1(tp, pr, rf)), triplet_f1_ci=[float(lo), float(hi)], predicted=int(pr),
             receiver_accuracy=[d["recv_ok"], d["recv_n"]], gesture_accuracy=[d["gest_ok"], d["gest_n"]],
             camera_precision=[d["cam_ok"], d["cam_pred"]], empty_clips=[d["neg_ok"], d["neg"]])
    out["models"][m] = o
    frac = lambda a: f"{a[0]}/{a[1]} ({a[0] / max(a[1], 1):.0%})"
    print(f"| {m} | {o['detection_f1']:.1%} | {o['triplet_precision']:.1%} | {o['triplet_recall']:.1%} | "
          f"**{o['triplet_f1']:.1%}** [{lo:.1%}, {hi:.1%}] | {frac(o['receiver_accuracy'])} | {frac(o['gesture_accuracy'])} | "
          f"{frac(o['camera_precision'])} | {frac(o['empty_clips'])} |")

print("\ntriplet F1 difference, row minus column (points), and its p value:")
print("| | " + " | ".join(order) + " |")
print("|---|" + "---|" * len(order))
for a in order:
    cells = []
    for b in order:
        if a == b:
            cells.append("")
            continue
        diff = boot[a] - boot[b]
        p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
        d0 = out["models"][a]["triplet_f1"] - out["models"][b]["triplet_f1"]
        out["pairs"][f"{a} vs {b}"] = dict(diff=d0, p=float(p))
        cells.append(f"{100 * d0:+.1f} (p={p:.3f})" if p >= 0.001 else f"{100 * d0:+.1f} (p<0.001)")
    print(f"| {a} | " + " | ".join(cells) + " |")

print("\nreceiver from the pose-cue classifier instead of the model's own (same detections):")
print("| model | own receiver right | classifier right | only own right | only classifier right | McNemar p |")
print("|---|---|---|---|---|---|")
for m in order:
    if m + "+cues" not in rows:
        continue
    own = {(i, k["ref"]): k["to_ok"] for i, r in rows[m].items() for k in r["matches"] if k["to_ok"] is not None}
    cue = {(i, k["ref"]): k["to_ok"] for i, r in rows[m + "+cues"].items() for k in r["matches"] if k["to_ok"] is not None}
    keys = sorted(set(own) & set(cue))
    b, c = sum(own[k] and not cue[k] for k in keys), sum(cue[k] and not own[k] for k in keys)
    p = mcnemar(b, c)
    out["cues"][m] = dict(n=len(keys), own=sum(own[k] for k in keys), cues=sum(cue[k] for k in keys), only_own=b,
                          only_cues=c, p=p)
    print(f"| {m} | {sum(own[k] for k in keys)}/{len(keys)} | {sum(cue[k] for k in keys)}/{len(keys)} | {b} | {c} | {p:.3f} |")

runs = {m: [m] + sorted(r for r in models if re.fullmatch(re.escape(m) + r"-r\d", r)) for m in order}
runs = {m: rs for m, rs in runs.items() if len(rs) > 1}
if runs:
    out["repeats"], out["repeat_pairs"] = {}, {}
    print("\nrepeat runs of the same model (triplet F1):")
    print("| model | runs | mean | sd | range | mean's 95% interval |")
    print("|---|---|---|---|---|---|")
    mean_boot = {m: np.mean([boot[r] for r in rs], 0) for m, rs in runs.items()}
    for m, rs in runs.items():
        v = [float(f1(*models[r][0].sum(0)[[1, 2, 3]])) for r in rs]
        lo, hi = np.percentile(mean_boot[m], [2.5, 97.5])
        out["repeats"][m] = dict(runs=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), ci=[float(lo), float(hi)])
        print(f"| {m} | " + ", ".join(f"{a:.1%}" for a in v) + f" | **{np.mean(v):.1%}** | {100 * np.std(v, ddof=1):.1f} | "
              f"{100 * (max(v) - min(v)):.1f} | [{lo:.1%}, {hi:.1%}] |")
    ms = sorted(runs, key=lambda m: -out["repeats"][m]["mean"])
    print("\nmean of the runs, row minus column (points), and its p value:")
    print("| | " + " | ".join(ms) + " |")
    print("|---|" + "---|" * len(ms))
    for a in ms:
        cells = []
        for b in ms:
            if a == b:
                cells.append("")
                continue
            diff = mean_boot[a] - mean_boot[b]
            p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
            d0 = out["repeats"][a]["mean"] - out["repeats"][b]["mean"]
            out["repeat_pairs"][f"{a} vs {b}"] = dict(diff=d0, p=float(p))
            cells.append(f"{100 * d0:+.1f} (p={p:.3f})" if p >= 0.001 else f"{100 * d0:+.1f} (p<0.001)")
        print(f"| {a} | " + " | ".join(cells) + " |")

RPRE = "judge_answers_test_cs441_recv_v0_"
rfiles = sorted(glob.glob(os.path.join(BENCH, RPRE + "*.json")))
if rfiles:
    Q = json.load(open(os.path.join(BENCH, "test_cs441_recv_v0.json")))["items"]
    qv = np.array([vi[x["video"]] for x in Q])
    one = np.array([x["kind"] == "one person" for x in Q])
    cls = {x["key"]: x["top1_in_to"] for x in json.load(open(os.path.join(BENCH, "recv_pred_cs441.json")))["items"]}
    cue = np.array([bool(cls.get(x["id"])) for x in Q])
    kinds = ["one person", "several / other", "camera", "none"]
    out["receiver_only"] = {}
    print(f"\nreceiver-only questions (sender, class and time given; {len(Q)} gestures, {int(one.sum())} with one person as receiver):")
    print("| model | right [95% interval] | " + " | ".join(kinds) + " | one person: model | classifier | only model right | only classifier right | McNemar p |")
    print("|---|---|" + "---|" * (len(kinds) + 5))
    N = np.zeros((len(videos), 1))
    np.add.at(N[:, 0], qv, 1)
    for f in rfiles:
        name = os.path.basename(f)[len(RPRE):-5].replace("_nothink", "").replace("_frames5", "")
        J = {r["id"]: r["ok"] for r in json.load(open(f))["items"]}
        ok = np.array([bool(J[x["id"]]) for x in Q])
        K = np.zeros(len(videos))
        np.add.at(K, qv, ok)
        lo, hi = np.percentile((W @ K) / np.maximum(W @ N[:, 0], 1), [2.5, 97.5])
        b, c = int((ok & ~cue & one).sum()), int((cue & ~ok & one).sum())
        by = {k: [int(sum(o for o, x in zip(ok, Q) if x["kind"] == k)), sum(x["kind"] == k for x in Q)] for k in kinds}
        out["receiver_only"][name] = dict(right=[int(ok.sum()), len(Q)], ci=[float(lo), float(hi)], by_receiver=by,
                                          one_person=dict(model=int((ok & one).sum()), classifier=int((cue & one).sum()),
                                                          n=int(one.sum()), only_model=b, only_classifier=c, p=mcnemar(b, c)))
        print(f"| {name} | {ok.sum()}/{len(Q)} ({ok.mean():.1%}) [{lo:.1%}, {hi:.1%}] | "
              + " | ".join(f"{by[k][0]}/{by[k][1]}" for k in kinds)
              + f" | {(ok & one).sum()}/{one.sum()} | {(cue & one).sum()}/{one.sum()} | {b} | {c} | "
              + (f"{mcnemar(b, c):.3f}" if mcnemar(b, c) >= 0.001 else "<0.001") + " |")

json.dump(out, open(os.path.join(BENCH, "cs441_stats.json"), "w"), indent=1)
