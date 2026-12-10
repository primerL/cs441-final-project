"""Course-project error breakdown (CS 441, 2026-12-09), from the judge files of the course test set
(judge_l2.py on test_cs441_v0.json): where the triplets are lost.

Every labeled gesture gets one outcome, in this order:
  right            matched (same sender, class, overlapping time) and the receiver is right (or not graded)
  wrong receiver   matched, receiver wrong
  wrong class      not matched; an unmatched prediction by the same sender overlaps it in time with another class
  wrong sender     not matched; an unmatched prediction of the same class overlaps it in time from another person
                   ("reversed" = that person is the labeled receiver)
  wrong time       not matched; an unmatched prediction by the same sender with the same class, no overlap
  missed           nothing in the answer corresponds to it
Every prediction (those about people without labels are left out, as in the judge) gets the mirror outcome, or
  no gesture in clip   the clip has no labeled gesture
  extra                the clip has gestures, none corresponds to it
Also: outcomes by gesture class, the class confusion of sender+time pairs, and what the wrong receivers were.
Usage: python errors_cs441.py [dir with the judge files] [model ...]
  -> prints the tables, writes <dir>/cs441_errors.json (with example clip ids per outcome)
"""
import glob
import json
import os
import sys
from collections import Counter

S = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(S, "..", "data", "bench")
DIR = sys.argv[1] if len(sys.argv) > 1 else BENCH
PRE = "judge_answers_test_cs441_v0_"
CLASSES = ["pointing", "reaching", "giving", "showing"]
REF_OUT = ["right", "wrong receiver", "wrong class", "wrong sender", "wrong time", "missed"]
PRED_OUT = ["right", "wrong receiver", "wrong class", "wrong sender", "wrong time", "extra", "no gesture in clip"]


def overlap(p, r):
    if p["start"] is None or p["end"] is None:
        return False
    s, e = sorted((p["start"], p["end"]))
    return min(e, r["end"]) >= max(s, r["start"])


def breakdown(x, r):
    """({ref index: outcome}, {pred index: outcome}, [(ref class, pred class)], [wrong-receiver kind])"""
    ref, pred = x["reference"], r["pred"]
    ro, po, conf, wrong = {}, {}, [], []
    for m in r["matches"]:
        ok = m["to_ok"] is not False
        ro[m["ref"]] = po[m["pred"]] = "right" if ok else "wrong receiver"
        conf.append((ref[m["ref"]]["gesture"], pred[m["pred"]]["gesture"]))
        if not ok:
            to, gt = pred[m["pred"]]["to"], ref[m["ref"]]["to"]
            wrong.append("said none" if not to else "said camera" if to == ["camera"] else "said out of frame" if to == ["out of frame"]
                         else "missed the camera" if gt == ["camera"] else "should be none" if not gt
                         else "superset of the right ones" if set(gt) < set(to) else "subset of the right ones" if set(to) < set(gt)
                         else "another person")
    free = set(r["false_pos"])
    tests = [("wrong class", lambda p, g: p["who"] == g["who"] and p["gesture"] != g["gesture"] and overlap(p, g)),
             ("wrong sender", lambda p, g: p["who"] != g["who"] and p["gesture"] == g["gesture"] and overlap(p, g)),
             ("wrong time", lambda p, g: p["who"] == g["who"] and p["gesture"] == g["gesture"])]
    for name, test in tests:
        for j in r["missed"]:
            if j in ro:
                continue
            for k in sorted(free):
                if test(pred[k], ref[j]):
                    ro[j] = po[k] = name
                    free.discard(k)
                    if name == "wrong class":
                        conf.append((ref[j]["gesture"], pred[k]["gesture"]))
                    if name == "wrong sender" and pred[k]["who"] in (ref[j]["to"] or ()):
                        po[k] = "wrong sender"
                        ro[j] = "wrong sender (reversed)"
                    break
    for j in r["missed"]:
        ro.setdefault(j, "missed")
    for k in free:
        po[k] = "extra" if ref else "no gesture in clip"
    return ro, po, conf, wrong


bench = {x["id"]: x for x in json.load(open(os.path.join(BENCH, "test_cs441_v0.json")))["items"]}
names = {os.path.basename(f)[len(PRE):-5].replace("_nothink", "").replace("_frames5", ""): f
         for f in sorted(glob.glob(os.path.join(DIR, PRE + "*.json")))}
pick = sys.argv[2:] or [n for n in names if "+cues" not in n]
out = {}
for n in pick:
    R, P, C, Wr = Counter(), Counter(), Counter(), Counter()
    by_class = {c: Counter() for c in CLASSES}
    examples = {}
    for r in json.load(open(names[n]))["items"]:
        x = bench[r["id"]]
        ro, po, conf, wrong = breakdown(x, r)
        for j, o in ro.items():
            o0 = o.replace(" (reversed)", "")
            R[o0] += 1
            R["reversed"] += o != o0
            by_class[x["reference"][j]["gesture"]][o0] += 1
            examples.setdefault(o0, []).append(r["id"])
        for k, o in po.items():
            P[o] += 1
            if o in ("extra", "no gesture in clip"):
                examples.setdefault(o, []).append(r["id"])
        C.update(conf)
        Wr.update(wrong)
    out[n] = dict(labeled=dict(R), predicted=dict(P), by_class={c: dict(v) for c, v in by_class.items()},
                  confusion={f"{a} -> {b}": v for (a, b), v in sorted(C.items())}, wrong_receiver=dict(Wr),
                  examples={o: sorted(set(v))[:40] for o, v in examples.items()})

pct = lambda a, n: f"{a} ({a / max(n, 1):.0%})"
print("what happened to the labeled gestures:")
print("| model | labeled | " + " | ".join(REF_OUT) + " |")
print("|---|---|" + "---|" * len(REF_OUT))
for n in pick:
    R = out[n]["labeled"]
    tot = sum(R.get(o, 0) for o in REF_OUT)
    print(f"| {n} | {tot} | " + " | ".join(pct(R.get(o, 0), tot) for o in REF_OUT) + " |")
print("\nwhat the predictions were:")
print("| model | predicted | " + " | ".join(PRED_OUT) + " |")
print("|---|---|" + "---|" * len(PRED_OUT))
for n in pick:
    P = out[n]["predicted"]
    tot = sum(P.values())
    print(f"| {n} | {tot} | " + " | ".join(pct(P.get(o, 0), tot) for o in PRED_OUT) + " |")
for n in pick:
    print(f"\n{n}: labeled gestures by class")
    print("| class | labeled | " + " | ".join(REF_OUT) + " |")
    print("|---|---|" + "---|" * len(REF_OUT))
    for c in CLASSES:
        v = out[n]["by_class"][c]
        tot = sum(v.values())
        print(f"| {c} | {tot} | " + " | ".join(pct(v.get(o, 0), tot) for o in REF_OUT) + " |")
    print("class of sender+time pairs, labeled -> predicted: " + ", ".join(
        f"{k} {v}" for k, v in out[n]["confusion"].items() if k.split(" -> ")[0] != k.split(" -> ")[1]))
    print("wrong receivers: " + ", ".join(f"{k} {v}" for k, v in sorted(out[n]["wrong_receiver"].items(), key=lambda t: -t[1]))
          + f"; reversed sender/receiver among wrong senders: {out[n]['labeled'].get('reversed', 0)}")
json.dump(out, open(os.path.join(DIR, "cs441_errors.json"), "w"), indent=1)
