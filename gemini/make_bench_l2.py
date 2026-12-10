"""Build the L2 "social relation graph" test items (user decisions 2026-11-10): the clip boundaries follow the original
annotations instead of a fixed 5 s window; the model gets only the clip (no sender, no receiver given) and must list
every social gesture: who -> gesture -> to whom, with its time.

Source: ORIGINAL annotations of the original videos on the test side of data/split_v3_proposal.json.
  - Doubled "end frame" tags: annotators often tag two consecutive frames "end frame"; extract_segments.py turns the
    second one into a 1-frame segment without a representative frame. Such a 1-frame piece that touches a segment of
    the same person and class is merged back into that segment (user, 2026-11-10); segments.json is left as is.
  - Clips: each gesture spans [start - PAD, end + PAD] (clipped to the video); gestures whose padded spans overlap go
    into one clip, so no gesture is cut by a clip boundary. v2 (user, 2026-11-10): a clip shorter than MIN_LEN is
    widened (evenly, the rest on the free side) to MIN_LEN without reaching any frame of a gesture outside it;
    neighbouring clips may then share a few gesture-free frames (user OK).
  - Negatives (user, 2026-11-10): as many as positive clips, no original gesture inside and >= NEG_GAP from every
    gesture, not overlapping any other clip; lengths drawn from the positive clip lengths; plain original labels
    (no extra check for missed gestures). Every frame of a negative must have at least one SAM3-tracked person
    (P or T track): spans with no track at all are blurred / black video (user, 2026-11-10). Reference [].
  - All original gestures are test gestures, with or without a receiver label (user, 2026-11-10: a pointing may have
    no receiver). receiver_required = the original annotation names a person ID, the camera or the out-of-frame
    flag anywhere in start..end; for the others (object box only, nothing labeled) the judge must not require a
    receiver. Plain original labels only - every original receiver field that can be answered is used (user,
    2026-11-10); object boxes are not drawn, so the object is asked as yes/no ("object": any related_objects
    label in start..end) instead of by ID.
    Switching receivers (user, 2026-11-10): the reference keeps them as a timed list [{at, to}]; the judge requires
    every distinct receiver and no extra one, order and times not graded. How unboxed persons are scored is open.
Usage: [BENCH_SIDE=train] python make_bench_l2.py   -> ../data/bench/test_l2_v2.json (train_l2_v2.json for the
       train side: fine-tuning data, user 2026-11-13), then render_bench_clips.py on it
(v1 = no widening, no negatives: 369 clips, kept for the first Gemini / Qwen runs)
"""
import json
import os
import random
from collections import Counter

from gt_vs_video import boxes_fn, short_id

S = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(S, "..", "data")
FPS = 5
PAD = 5                                           # frames (1 s) before and after each gesture
MIN_LEN = 25                                      # frames (5 s): shortest clip (user, 2026-11-10)
NEG_GAP = 5                                       # frames (1 s) between a negative clip and any gesture
random.seed(0)
SIDE = os.environ.get("BENCH_SIDE", "test")

split = json.load(open(os.path.join(D, "split_v3_proposal.json")))["original"]
videos = sorted(v for v, s in split.items() if s == SIDE)
segs = [s for s in json.load(open(os.path.join(D, "segments.json"))) if s["video_id"] in set(videos)]
dur = json.load(open(os.path.join(D, "split.json")))["duration_sec"]
# OFF since 2026-11-10: the user chose the plain original annotations; round-1 review fixes are archived in
# l2_label_fixes_round1_unused.json and are NOT read. Format if ever re-enabled - user review fixes, matched on (video, sender, frames after the fragment merge): "to" adds a receiver label
# (incl. "self", "group"), "remove" deletes a gesture that is not there, "drop_clip" drops the clip holding it
FIX = os.path.join(D, "bench", "l2_label_fixes.json")
fixes = json.load(open(FIX)) if os.path.exists(FIX) else []


def yes(x):
    return x in (True, "True")


def merge_fragments(ss):
    """fold 1-frame pieces without a representative frame into the touching segment of the same person and class
    (repeated, so a run of several doubled end frames collapses into one segment)"""
    keep, n = [], 0
    by = {}
    for s in ss:
        by.setdefault((s["video_id"], s["person_id"], s["gesture"]), []).append(s)
    for run in by.values():
        run.sort(key=lambda s: s["start_frame"])
        while True:                               # hosts with a representative frame first, then other pieces
            hit = next(((i, o) for real in (True, False) for i, s in enumerate(run)
                        if not s["representative_frames"] and s["start_frame"] == s["end_frame"]
                        for o in run if o is not s and bool(o["representative_frames"]) >= real
                        and s["start_frame"] in (o["end_frame"] + 1, o["start_frame"] - 1)), None)
            if not hit:
                break
            i, host = hit
            piece = run.pop(i)
            f = piece["start_frame"]
            host["non_representative_receiver_labels"] = (host["non_representative_receiver_labels"] or []) + \
                (piece["non_representative_receiver_labels"] or [])
            host["end_frame"], host["start_frame"] = max(host["end_frame"], f), min(host["start_frame"], f)
            n += 1
        keep += run
    return keep, n


def receiver(r):
    if yes(r["target_person_camera"]):
        return "camera", ["camera"]
    if r["target_person_ids"]:
        return "person", [f"P{i}" for i in r["target_person_ids"]]
    if yes(r["target_out_of_frame"]):
        return "out_of_frame", ["out of frame"]          # the original target_out_of_frame flag (user, 2026-11-10)
    return ("object", []) if r.get("related_objects") else ("none", [])


def labeled(s):
    """(receiver_status, [(label, kind, to)]); a receiver label anywhere in start..end counts, not only on the
    representative frame (user, 2026-11-10)"""
    labels = [{**r, "frame_tag": "representative frame"} for r in s["representative_frames"] or []] + \
        list(s["non_representative_receiver_labels"] or [])
    reps = [(r, *receiver(r)) for r in sorted(labels, key=lambda r: r["frame"])]
    reps += [({"frame": s["start_frame"], "frame_tag": "user fix"},
              fx["to"][0] if fx["to"] in (["self"], ["group"]) else "person", fx["to"]) for fx in fix(s, "to")]
    kinds = {k for _, k, _ in reps}
    return ("person/camera" if kinds & {"person", "camera"} else "group" if "group" in kinds
            else "self" if "self" in kinds else "out_of_frame" if "out_of_frame" in kinds
            else "object" if "object" in kinds else "none" if reps else "no_label"), reps


def fix(s, key):
    return [fx for fx in fixes if key in fx and fx["video"] == s["video_id"] and fx["who"] == f"P{s['person_id']}"
            and fx["frames"] == [s["start_frame"], s["end_frame"]]]


WITH_RECEIVER = ("person/camera", "out_of_frame")
segs, n_frag = merge_fragments(segs)
n_removed = sum(bool(fix(s, "remove")) for s in segs)
segs = [s for s in segs if not fix(s, "remove")]
items, dropped, windows = [], Counter(), {}
for v in videos:
    n = int(dur[v] * FPS)
    vs = sorted((s for s in segs if s["video_id"] == v), key=lambda s: s["start_frame"])
    groups = []
    for s in vs:
        a, b = max(1, s["start_frame"] - PAD), min(n, s["end_frame"] + PAD)
        if groups and a <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], b)
            groups[-1][2].append(s)
        else:
            groups.append([a, b, [s]])
    G = [s["start_frame"] for s in vs], [s["end_frame"] for s in vs]
    for gr in groups:                             # widen to MIN_LEN without touching a gesture of another clip
        a, b, gs = gr
        lo = max([1] + [e + 1 for s, e in zip(*G) if e < a])
        hi = min([n] + [s - 1 for s, e in zip(*G) if s > b])
        need = MIN_LEN - (b - a + 1)
        if need > 0:
            a, b = max(lo, a - need // 2), min(hi, b + need - need // 2)
            a = max(lo, a - max(0, MIN_LEN - (b - a + 1)))
            b = min(hi, b + max(0, MIN_LEN - (b - a + 1)))
            gr[0], gr[1] = a, b
    boxes = boxes_fn(v)
    no_track = [(f, f) for f in range(1, n + 1) if not boxes(f)]
    windows[v] = (n, [(s - NEG_GAP, e + NEG_GAP) for s, e in zip(*G)] + no_track, [(a, b) for a, b, _ in groups])
    for c0, c1, gs in groups:
        if any(fix(s, "drop_clip") for s in gs):
            dropped["clip dropped on review"] += 1
            continue
        sec = lambda f: round((f - c0) / FPS, 1)
        out = []
        for s in gs:
            p = f"P{s['person_id']}"
            status, reps = labeled(s)
            recs = {q for _, _, to in reps for q in to if q not in ("camera", "out of frame", "self", "group")}
            out.append({"who": p, "gesture": s["gesture"], "start": sec(s["start_frame"]), "end": sec(s["end_frame"] + 1),
                        "frames": [s["start_frame"], s["end_frame"]], "receiver_status": status,
                        "receiver_required": status in WITH_RECEIVER,
                        # yes/no instead of naming the object: object boxes are not drawn (user, 2026-11-10)
                        "object": any(r.get("related_objects") for r, _, _ in reps),
                        # every receiver-labeled frame with the original fields as annotated
                        "receivers": [{"at": sec(r["frame"]), "to": to, "kind": k, "frame_tag": r["frame_tag"],
                                       "original": {q: r[q] for q in ("target_person_ids", "target_person_camera",
                                                                       "target_out_of_frame", "related_objects") if q in r}}
                                      for r, k, to in reps],
                        "switching": len({tuple(to) for _, k, to in reps if to}) > 1,
                        "sender_visible_frames": sum(p in boxes(f) for f in range(s["start_frame"], s["end_frame"] + 1)),
                        "receiver_visible_frames": {q: sum(q in boxes(f) for f in range(c0, c1 + 1)) for q in sorted(recs)}})
        items.append({"id": f"L2_{len(items):05d}", "video": v, "window": [c0, c1], "duration": round((c1 - c0 + 1) / FPS, 1),
                      "clip": f"{short_id(v)}_{c0:05d}_{c1:05d}.mp4", "gestures": out, "negative": False})

# negatives: one per positive clip, length drawn from the positive lengths, placed uniformly over all free positions
n_pos, neg_skipped = len(items), 0
lengths = [x["window"][1] - x["window"][0] + 1 for x in items]
for _ in range(n_pos):
    for _try in range(50):
        L = random.choice(lengths)
        starts = [(v, f) for v, (n, busy, taken) in windows.items() for f in range(1, n - L + 2)
                  if not any(f <= e and s <= f + L - 1 for s, e in busy + taken)]
        if starts:
            break
        neg_skipped += 1
    v, c0 = random.choice(starts)
    c1 = c0 + L - 1
    windows[v][2].append((c0, c1))
    items.append({"id": "", "video": v, "window": [c0, c1], "duration": round(L / FPS, 1),
                  "clip": f"{short_id(v)}_{c0:05d}_{c1:05d}.mp4", "gestures": [], "negative": True})
items.sort(key=lambda x: (x["video"], x["window"][0]))
for k, x in enumerate(items):
    x["id"] = f"L2_{k:05d}"

# draft question (wording to be confirmed by the user); the answer format is suggested, not enforced
Q = ("This is a video clip of a multi-person scene, with audio. Each person is marked with a colored box and an ID "
     "(P1, P2, ...). The time within the clip is shown in the black strip under the picture.\n\n"
     "A social gesture is a gesture done for another person (or several people, or the camera viewer): pointing, "
     "showing, giving or reaching. List every social gesture in this clip: who makes it, which type it is, to whom it "
     "is directed (person IDs; \"camera\" for the camera viewer; \"out of frame\" for someone outside the "
     "picture; [] if there is no particular receiver; if the receiver changes during the gesture, list all of them), "
     "whether it is related to an object (for example pointing "
     "at a thing, or showing, giving or reaching for an item), and when it starts and ends.\n"
     "Reply in JSON, for example [{{\"who\": \"P2\", \"gesture\": \"pointing\", \"to\": [\"P4\"], \"object\": false, "
     "\"start\": 1.2, \"end\": 3.8}}]. Reply [] if there is no social gesture.")


def ref_to(g):
    """reference receiver for the judge: None = not graded; a list; or [{at, to}] when the receiver changes (graded as
    the set of all receivers in it, order not required)"""
    rs = [r for r in g["receivers"] if r["to"]]
    if not g["receiver_required"]:
        return None
    if g["switching"]:
        return [{"at": r["at"], "to": r["to"]} for r in rs]
    return rs[0]["to"]


for x in items:
    x["question"] = Q.format()          # the same question for every clip (user, 2026-11-10)
    x["reference"] = [{"who": g["who"], "gesture": g["gesture"], "to": ref_to(g), "object": g["object"],
                       "start": g["start"], "end": g["end"]} for g in x["gestures"]]

os.makedirs(os.path.join(D, "bench"), exist_ok=True)
out = os.path.join(D, "bench", f"{SIDE}_l2_v2.json")
json.dump({"videos": videos, "fps": FPS, "pad_frames": PAD, "min_len_frames": MIN_LEN, "neg_gap_frames": NEG_GAP,
           "fragments_merged": n_frag, "removed_on_review": n_removed,
           "dropped": dict(dropped), "items": items},
          open(out, "w"), indent=1, ensure_ascii=False)

G = [g for x in items for g in x["gestures"]]
L = sorted(x["duration"] for x in items)
print(out)
print("fragments merged", n_frag, "| gestures", len(G), dict(Counter(g["gesture"] for g in G)))
print("positives", n_pos, "| negatives", len(items) - n_pos, "| negative lengths redrawn (no room)", neg_skipped)
for tag, xs in (("positive", [x for x in items if not x["negative"]]), ("negative", [x for x in items if x["negative"]])):
    L = sorted(x["duration"] for x in xs)
    print(tag, "clips", len(xs), "| duration s: median", L[len(L) // 2], "min", L[0], "max", L[-1], "| total min", round(sum(L) / 60))
L = sorted(x["duration"] for x in items)
print("all clips", len(items), "| duration s: median", L[len(L) // 2], "p90", L[9 * len(L) // 10], "max", L[-1],
      "| >20 s", sum(d > 20 for d in L), "| total min", round(sum(L) / 60))
print("gestures per clip", dict(sorted(Counter(min(len(x["gestures"]), 5) for x in items).items())))
print("receiver_status", dict(Counter(g["receiver_status"] for g in G)), "| switching", sum(g["switching"] for g in G))
print("dropped", dict(dropped), "| removed on review", n_removed,
      "| receiver_required", dict(Counter(g["receiver_required"] for g in G)),
      "| object", dict(Counter(g["object"] for g in G)))
print("sender never boxed", sum(not g["sender_visible_frames"] for g in G),
      "| receiver never boxed in clip", sum(not all(g["receiver_visible_frames"].values()) for g in G))
