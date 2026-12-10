"""Course project (CS 441): agreement between the blind re-annotation (make_blind_pack_cs441.py: annotators who saw
only the clips) and the test labels, with the same rules as the judge (judge_l2.py): a gesture agrees when sender
and class are the same and the times overlap (greedy by IoU); the triplet agrees when the receiver set is also the
same (where the label grades it). Gestures by people without labels, and the label's "ignore" pieces, are left out.

Per annotator (on the clips they finished), against the labels:
  detection / triplet precision, recall, F1     the annotator scored like a model
  receiver agreement on the detected gestures, class agreement on sender+time pairs
  clip level: has a gesture or not (agreement and Cohen's kappa)
  the models' triplet F1 on the same clips (from their judge files), for a human reference point
Between two annotators (clips both finished): the same detection / triplet F1 with one as the reference (every
receiver graded, nothing ignored; F1 is symmetric), and clip-level kappa.

Usage: python agree_cs441.py <blind_*.json> [more ...] [--judges <dir with judge_answers_test_cs441_v0_*.json>]
  -> prints the tables, writes ../data/bench/cs441_agreement.json
"""
import glob
import json
import os
import sys

S = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(S, "..", "data", "bench")
ARGS = sys.argv[1:]
JUDGES = ARGS[ARGS.index("--judges") + 1] if "--judges" in ARGS else B
FILES = [a for k, a in enumerate(ARGS) if not a.startswith("--") and (k == 0 or ARGS[k - 1] != "--judges")]
PRE = "judge_answers_test_cs441_v0_"


def iou(a, b):
    s, e = sorted((a["start"], a["end"]))
    if s == e:
        return 1e-6 if b["start"] <= s <= b["end"] else 0.0
    return max(0.0, min(e, b["end"]) - max(s, b["start"])) / (max(e, b["end"]) - min(s, b["start"]))


def grade(x, pred):
    """judge_l2.grade without the object field: (matches [(ref, pred, receiver ok / None)], n graded predictions)"""
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) for j, r in enumerate(x["reference"])
                    if p["who"] == r["who"] and p["gesture"] == r["gesture"]), reverse=True)
    up, ur, m = set(), set(), []
    for v, i, j in pairs:
        if v > 0 and i not in up and j not in ur:
            up.add(i), ur.add(j)
            m.append((j, i, set(x["reference"][j]["to"] or ()) == set(pred[i]["to"]) if x["gestures"][j]["receiver_required"] else None))
    ign = [i for i in range(len(pred)) if i not in up and (
        pred[i]["who"] in x.get("ungraded_who", ()) or any(pred[i]["who"] == g["who"] and pred[i]["gesture"] == g["gesture"]
                                                           and iou(pred[i], g) > 0 for g in x.get("ignore", [])))]
    return m, len(pred) - len(ign)


def class_blind(x, pred):
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) for j, r in enumerate(x["reference"])
                    if p["who"] == r["who"] and p["who"] not in x.get("ungraded_who", ())), reverse=True)
    up, ur, n, ok = set(), set(), 0, 0
    for v, i, j in pairs:
        if v > 0 and i not in up and j not in ur:
            up.add(i), ur.add(j)
            n, ok = n + 1, ok + (pred[i]["gesture"] == x["reference"][j]["gesture"])
    return ok, n


def prf(tp, n_pred, n_ref):
    p, r = tp / max(n_pred, 1), tp / max(n_ref, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * tp / max(n_pred + n_ref, 1), 4)}


def kappa(a, b):
    """Cohen's kappa of two yes/no lists"""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / max(n, 1)
    pa, pb = sum(a) / max(n, 1), sum(b) / max(n, 1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def score(items, answers):
    """items: bench items; answers: {id: [gestures]} -> summary over the items that have an answer"""
    det = tri = n_pred = n_ref = to_n = to_ok = cb_ok = cb_n = 0
    has_ref, has_pred = [], []
    for x in items:
        if x["id"] not in answers:
            continue
        pred = answers[x["id"]]
        m, graded = grade(x, pred)
        det, tri = det + len(m), tri + sum(t is not False for _, _, t in m)
        n_pred, n_ref = n_pred + graded, n_ref + len(x["reference"])
        to_n, to_ok = to_n + sum(t is not None for _, _, t in m), to_ok + sum(t is True for _, _, t in m)
        ok, n = class_blind(x, pred)
        cb_ok, cb_n = cb_ok + ok, cb_n + n
        has_ref.append(bool(x["reference"])), has_pred.append(graded > 0)
    return {"clips": len(has_ref), "labeled_gestures": n_ref, "annotated_gestures": n_pred, "detection": prf(det, n_pred, n_ref),
            "triplet": prf(tri, n_pred, n_ref), "receiver_agreement": [to_ok, to_n], "class_agreement": [cb_ok, cb_n],
            "clip_has_gesture": {"agree": sum(a == b for a, b in zip(has_ref, has_pred)), "n": len(has_ref),
                                 "kappa": kappa(has_ref, has_pred)}}


def as_bench(items, answers):
    """an annotator's answers as reference items (every receiver graded, nothing ignored)"""
    return [{"id": x["id"], "reference": answers[x["id"]], "gestures": [{"receiver_required": True}] * len(answers[x["id"]])}
            for x in items if x["id"] in answers]


def main():
    items = json.load(open(os.path.join(B, "test_cs441_blind_v0.json")))["items"]
    ann = {}
    for f in FILES:
        d = json.load(open(f))
        ann[d.get("annotator") or os.path.basename(f)] = d["done"]
    out = {"vs_labels": {}, "models_on_same_clips": {}, "between_annotators": {}}
    pc = lambda v: f"{100 * v:.1f}%"
    fr = lambda a: f"{a[0]}/{a[1]}" + (f" ({100 * a[0] / a[1]:.0f}%)" if a[1] else "")
    print("blind annotators against the test labels:")
    print("| annotator | clips | labeled / annotated gestures | detection P / R / F1 | triplet P / R / F1 | receiver | class | clip has a gesture | kappa |")
    print("|---|---|---|---|---|---|---|---|---|")
    for a, ans in ann.items():
        s = out["vs_labels"][a] = score(items, ans)
        d, t, c = s["detection"], s["triplet"], s["clip_has_gesture"]
        print(f"| {a} | {s['clips']} | {s['labeled_gestures']} / {s['annotated_gestures']} | {pc(d['precision'])} / {pc(d['recall'])} / **{pc(d['f1'])}** | "
              f"{pc(t['precision'])} / {pc(t['recall'])} / **{pc(t['f1'])}** | {fr(s['receiver_agreement'])} | {fr(s['class_agreement'])} | "
              f"{c['agree']}/{c['n']} | {c['kappa']:.2f} |")
    done_all = set.intersection(*(set(a) for a in ann.values())) if ann else set()
    sub = [x for x in items if x["id"] in done_all]
    files = sorted(f for f in glob.glob(os.path.join(JUDGES, PRE + "*.json")) if "+cues" not in f)
    if files and sub:
        print(f"\nmodels on the {len(sub)} clips every annotator finished (triplet F1 against the labels):")
        print("| model | detection F1 | triplet P / R / F1 |")
        print("|---|---|---|")
        for f in files:
            name = os.path.basename(f)[len(PRE):-5].replace("_nothink", "").replace("_frames5", "")
            J = {r["id"]: r for r in json.load(open(f))["items"]}
            det = tri = n_pred = n_ref = 0
            for x in sub:
                r = J[x["source_id"]]
                det, tri = det + len(r["matches"]), tri + sum(m["full_ok"] for m in r["matches"])
                n_pred, n_ref = n_pred + len(r["pred"]) - len(r["ignored"]), n_ref + len(x["reference"])
            d, t = prf(det, n_pred, n_ref), prf(tri, n_pred, n_ref)
            out["models_on_same_clips"][name] = {"detection": d, "triplet": t}
            print(f"| {name} | {pc(d['f1'])} | {pc(t['precision'])} / {pc(t['recall'])} / **{pc(t['f1'])}** |")
    names = list(ann)
    if len(names) > 1:
        print("\nbetween annotators (clips both finished):")
        print("| pair | clips | gestures | detection F1 | triplet F1 | clip has a gesture | kappa |")
        print("|---|---|---|---|---|---|---|")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                both = [x for x in items if x["id"] in ann[a] and x["id"] in ann[b]]
                s = score(as_bench(both, ann[a]), ann[b])
                out["between_annotators"][f"{a} vs {b}"] = s
                c = s["clip_has_gesture"]
                print(f"| {a} vs {b} | {s['clips']} | {s['labeled_gestures']} / {s['annotated_gestures']} | {pc(s['detection']['f1'])} | "
                      f"{pc(s['triplet']['f1'])} | {c['agree']}/{c['n']} | {c['kappa']:.2f} |")
    json.dump(out, open(os.path.join(B, "cs441_agreement.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
