"""Course project (CS 441): a blind re-annotation pack for the course test set (test_cs441_v0.json).
The annotator gets what the models get - the rendered clip (boxes, IDs, time strip) and the task text of the
question - and nothing else: no existing label, no model output, no hint whether a clip has a gesture. They list the
social gestures of each clip (who, type, to whom, start, end) in a local web page and download a JSON file.

Sample (seed 0): per test video PER_VIDEO clips with gestures and PER_VIDEO without, at most MAX_S seconds long
(annotation time); a video with too few gives what it has and the rest is drawn from all remaining clips.
Clips get neutral names (B001.mp4 ...) in shuffled order.

Usage: python make_blind_pack_cs441.py <dir with the rendered test clips>   (--list alone prints the clips needed)
  -> ../data/bench/test_cs441_blind_v0.json        the sampled items as a bench (ids B001..., with the labels: NOT
                                                   part of the pack), graded by judge_l2.py via agree_cs441.py
     ../data/bench/cs441_blind_pack/{index.html, clips/}   the pack to hand out (zip it)
"""
import json
import os
import random
import shutil
import sys

S = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(S, "..", "data", "bench")
SRC = "test_cs441_v0.json"
PER_VIDEO, MAX_S = 2, 30.0
PACK = os.path.join(B, "cs441_blind_pack")
CLIPS = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
random.seed(0)

src = json.load(open(os.path.join(B, SRC)))
ok = [x for x in src["items"] if x["duration"] <= MAX_S]
pick = []
for neg in (False, True):
    want = PER_VIDEO * len({x["video"] for x in src["items"]})
    got = []
    for v in sorted({x["video"] for x in ok}):
        pool = [x for x in ok if x["video"] == v and x["negative"] == neg]
        got += random.sample(pool, min(PER_VIDEO, len(pool)))
    rest = [x for x in ok if x["negative"] == neg and x not in got]
    got += random.sample(rest, want - len(got))
    pick += got
random.shuffle(pick)

items, page = [], []
for k, x in enumerate(pick, 1):
    bid = f"B{k:03d}"
    items.append({**x, "id": bid, "source_id": x["id"], "source_clip": x["clip"], "clip": bid + ".mp4"})
    page.append({"id": bid, "clip": bid + ".mp4", "duration": x["duration"],
                 "people": sorted(set(x["subjects"]) | set(x["ungraded_who"]), key=lambda p: int(p[1:]))})
json.dump({"source": SRC, "clips_dir": "cs441_blind_pack/clips", "per_video": PER_VIDEO, "max_s": MAX_S, "items": items},
          open(os.path.join(B, "test_cs441_blind_v0.json"), "w"), indent=1, ensure_ascii=False)

os.makedirs(os.path.join(PACK, "clips"), exist_ok=True)
html = open(os.path.join(S, "blind_pack_cs441.html")).read()
assert "/*ITEMS*/[]" in html
open(os.path.join(PACK, "index.html"), "w").write(html.replace("/*ITEMS*/[]", json.dumps(page)))
shutil.copy(os.path.join(S, "blind_pack_cs441_readme.txt"), os.path.join(PACK, "README.txt"))
missing = 0
for x in items:
    f = os.path.join(CLIPS, x["source_clip"]) if CLIPS else ""
    if os.path.exists(f):
        shutil.copy(f, os.path.join(PACK, "clips", x["clip"]))
    else:
        missing += 1
G = [g for x in items for g in x["reference"]]
print("clips", len(items), "| with gestures", sum(not x["negative"] for x in items), "| videos", len({x["video"] for x in items}),
      "| minutes", round(sum(x["duration"] for x in items) / 60, 1), "| clip files missing", missing)
print("labeled gestures in them", len(G), {c: sum(g["gesture"] == c for g in G) for c in ("pointing", "reaching", "giving", "showing")},
      "| receiver graded", sum(g["to"] is not None for g in G))
print("source clips:", " ".join(x["source_clip"] for x in items) if "--list" in sys.argv else "(--list to print)")
