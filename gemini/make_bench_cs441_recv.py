"""Course project (CS 441): the proposal's diagnostic "recipient accuracy given the true sender and gesture".
One question per receiver-graded gesture of the course test set (test_cs441_v0.json, make_bench_cs441.py; the same
clips, nothing re-cut): the question states the sender, the gesture class and its time in the clip, and asks only to
whom it is directed. Every model then answers the same gestures, so the receiver accuracies are comparable with each
other and with the pose-cue classifier (agent/recv_classifier.py, which is given the same three things).

Reference = the test set's receiver list (person IDs / "camera" / [] for no particular receiver). Gestures whose
receiver is not graded there (no label, or the receiver is not boxed) are left out.
The example ID in the reply format is never the sender or a right receiver (as in make_bench_l2recv.py).
QUESTION WORDING: draft by Claude 2026-12-09, shown to the user before any model is run on it.

Usage: python make_bench_cs441_recv.py  -> ../data/bench/test_cs441_recv_v0.json (clips in clips_test_cs441_v0/)
       run: run_bench_l2.py <model> ../data/bench/test_cs441_recv_v0.json frames ; grade: judge_cs441_recv.py
"""
import json
import os
from collections import Counter

S = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(S, "..", "data", "bench")
SRC = "test_cs441_v0.json"
Q = ("This is a video clip of a multi-person scene, with audio. Each person is marked with a colored box and an ID "
     "(P1, P2, ...). The time within the clip is shown in the black strip under the picture.\n\n"
     "A social gesture is a gesture done for another person (or several people, or the camera viewer): pointing, "
     "showing, giving or reaching. From {s:.1f} s to {e:.1f} s in this clip, {who} makes a {g} gesture. To whom is it "
     "directed? Answer with person IDs; \"camera\" for the camera viewer; \"out of frame\" for someone outside the "
     "picture; [] if there is no particular receiver; if the receiver changes during the gesture, list all of them.\n"
     "Reply in JSON, for example {{\"to\": [\"{ex}\"]}}.")

src = json.load(open(os.path.join(B, SRC)))
items = []
for x in src["items"]:
    for j, r in enumerate(x["reference"]):
        if r["to"] is None:
            continue
        ex = next(f"P{k}" for k in range(1, 20) if f"P{k}" != r["who"] and f"P{k}" not in r["to"])
        items.append({"id": f"{x['id']}/{j}", "video": x["video"], "window": x["window"], "duration": x["duration"],
                      "clip": x["clip"], "l3_id": x["id"], "ref": j, "who": r["who"], "gesture": r["gesture"],
                      "start": r["start"], "end": r["end"], "to": r["to"],
                      "kind": "none" if not r["to"] else "camera" if r["to"] == ["camera"]
                      else "one person" if len(r["to"]) == 1 and r["to"][0].startswith("P") else "several / other",
                      "question": Q.format(s=r["start"], e=r["end"], who=r["who"], g=r["gesture"], ex=ex)})
out = os.path.join(B, "test_cs441_recv_v0.json")
json.dump({"source": SRC, "clips_dir": "clips_" + SRC.replace(".json", ""), "items": items}, open(out, "w"), indent=1,
          ensure_ascii=False)
print(out)
print("questions", len(items), "| clips", len({x["clip"] for x in items}), "| videos", len({x["video"] for x in items}))
print("receiver", dict(Counter(x["kind"] for x in items)), "| class", dict(Counter(x["gesture"] for x in items)))
