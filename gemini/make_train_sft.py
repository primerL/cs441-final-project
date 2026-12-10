"""A small fine-tuning set for all three tasks (user, 2026-11-13: one model for the three tasks, a light fine-tune that
should show some gain, not the whole training split). Only original videos on the train side of
data/split_v3_proposal.json (the same split as the test set, so no source is shared with it).
  - L3 / L2: the test-set builders run on the train side first:
        BENCH_SIDE=train python make_bench_l2.py; BENCH_SIDE=train python make_bench_l2recv.py
    then N_L3 clips (half with gestures, half without) and N_L2 receiver questions on those clips (half empty).
    Labels = the original annotations, as in the test set. The answer is the test reference in the asked JSON format:
    an ungraded receiver (object only / no label) becomes [], a switching receiver the list of all its receivers.
  - L1: N_L1 windows of WINDOW_S seconds, one (video, person) each, drawn at random among persons with a box in at least
    half of the window's frames. Labels = what the test check started from: Gemini stage-2 labels plus the original
    social gestures (build_check_pack.units_of), cut to the window; no-gesture / suspected-gesture are not listed;
    receivers parsed as in make_bench_l1.py ("no-ID" and "?" dropped). Question = the L1 test question; times are
    seconds within the window (the window's own time strip). The test asks about whole videos; windows keep the
    training sequences short.
Each item: {id, task, clips_dir, clip, mode (frames = all 5 fps frames, frames1 = 1 fps), question, answer (JSON text)}.
Usage (on the server, where tracks and videos are):
    python make_train_sft.py   -> ../data/bench/train_sft_v0.json, train_sft_l3.json, train_sft_l1.json
    python render_bench_clips.py ../data/bench/train_sft_l3.json; python render_bench_clips.py ../data/bench/train_sft_l1.json
  More data (user, 2026-11-14: v0 gain looked small): SFT_VER=v1 SFT_N=1200 python make_train_sft.py
    -> train_sft_v1.json, train_sft_v1_l3.json, train_sft_v1_l1.json (clips_train_sft_v1_l3 / _l1); same recipe, N per task
  Whole training split (user, 2026-11-19 "全量的sft"): SFT_VER=full python make_train_sft.py
    -> train_sft_full*.json: every L3 clip (with and without gestures), every L2 receiver question on them, and for L1
    every (video, person) tiled into non-overlapping WINDOW_S windows (the last one ends at the video end, so it may
    overlap the one before), each kept when the person is boxed in at least half of its frames.
"""
import json
import os
import random

from build_check_pack import TAG, units_of
from gt_vs_video import boxes_fn, short_id
from make_bench_l1 import CLASSES, SOCIAL, question as l1_question, receivers

S = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(S, "..", "data", "bench")
FPS = 5
VER = os.environ.get("SFT_VER", "v0")
FULL = VER == "full"
N_L3 = N_L2 = N_L1 = int(os.environ.get("SFT_N", 400))
PART = "train_sft" if VER == "v0" else f"train_sft_{VER}"        # v0 kept its original part names
WINDOW_S = 60
random.seed(0)


def dumps(x):
    return json.dumps(x, ensure_ascii=False)


def to_list(to):
    """test reference receiver -> the answer's list (None = not graded -> []; [{at, to}] switching -> all, in order)"""
    if not to:
        return []
    if isinstance(to[0], dict):
        out = []
        for r in to:
            out += [t for t in r["to"] if t not in out]
        return out
    return to


def pick_half(xs, n, neg):
    pos, ng = [x for x in xs if not neg(x)], [x for x in xs if neg(x)]
    return random.sample(pos, min(n // 2, len(pos))) + random.sample(ng, min(n - n // 2, len(ng)))


# L3 + L2 -----------------------------------------------------------------------------------------------------------
l3 = json.load(open(os.path.join(B, "train_l2_v2.json")))
l2 = json.load(open(os.path.join(B, "train_l2recv_v1.json")))["items"]
l3_items = sorted(l3["items"] if FULL else pick_half(l3["items"], N_L3, lambda x: x["negative"]), key=lambda x: x["id"])
clips = {x["clip"] for x in l3_items}
l2_items = [x for x in l2 if x["clip"] in clips]
l2_items = sorted(l2_items if FULL else pick_half(l2_items, N_L2, lambda x: x["negative"]), key=lambda x: x["id"])
json.dump(dict(l3, items=l3_items), open(os.path.join(B, f"{PART}_l3.json"), "w"), indent=1, ensure_ascii=False)
out = [dict(id=x["id"], task="L3", clips_dir=f"clips_{PART}_l3", clip=x["clip"], mode="frames", question=x["question"],
            answer=dumps([dict(who=g["who"], gesture=g["gesture"], to=to_list(g["to"]), object=g["object"],
                               start=g["start"], end=g["end"]) for g in x["reference"]])) for x in l3_items]
out += [dict(id=x["id"], task="L2", clips_dir=f"clips_{PART}_l3", clip=x["clip"], mode="frames", question=x["question"],
             answer=dumps([dict(who=g["who"], gesture=g["gesture"], object=g["object"], start=g["start"], end=g["end"])
                           for g in x["reference"]])) for x in l2_items]

# L1 ----------------------------------------------------------------------------------------------------------------
split = json.load(open(os.path.join(S, "..", "data", "split_v3_proposal.json")))["original"]
videos = sorted(v for v, s in split.items() if s == "train")
L = WINDOW_S * FPS
cands = []
units, boxes, nf = {}, {}, {}
for v in videos:
    f = os.path.join(S, f"lab2_{v}_{TAG}.json")
    if not os.path.exists(f):
        continue
    units[v] = units_of(v, json.load(open(f))["items"])
    nf[v] = max(u["end"] for u in units[v]) + 1
    if nf[v] < L:
        continue
    cands += [(v, p) for p in sorted({u["person"] for u in units[v]})]
def windows():
    """(video, person, first frame): random draws (v0 / v1), or every tile of every (video, person) (full)"""
    if FULL:
        for v, p in cands:
            for w0 in sorted({*range(0, nf[v] - L + 1, L), nf[v] - L}):
                yield v, p, w0
        return
    for _ in range(50 * N_L1):
        v, p = random.choice(cands)
        yield v, p, random.randrange(0, nf[v] - L + 1)


l1_items, seen = [], set()
for v, p, w0 in windows():
    if not FULL and len(l1_items) >= N_L1:
        break
    w1 = w0 + L - 1
    if not FULL and (v, p, w0 // L) in seen:
        continue
    bx = boxes.setdefault(v, boxes_fn(v))
    if sum(p in bx(f) for f in range(w0, w1 + 1)) < L / 2:
        continue
    seen.add((v, p, w0 // L))
    gs = []
    for u in units[v]:
        if u["person"] != p or u["label"] not in CLASSES or u["end"] < w0 or u["start"] > w1:
            continue
        g = dict(start=round((max(u["start"], w0) - w0) / FPS, 1), end=round((min(u["end"], w1) - w0 + 1) / FPS, 1),
                 gesture=u["label"])
        if u["label"] in SOCIAL:
            g["to"] = [r for r in receivers(u["toward"]) if r != "no-ID"]
        gs.append(g)
    gs.sort(key=lambda g: g["start"])
    iid = f"T1_{len(l1_items):04d}"
    clip = f"{short_id(v)}_{w0:05d}_{w1:05d}.mp4"
    l1_items.append(dict(id=iid, video=v, window=[w0, w1], clip=clip, subject=p))
    out.append(dict(id=iid, task="L1", clips_dir=f"clips_{PART}_l1", clip=clip, mode="frames1", question=l1_question(p),
                    answer=dumps({"gestures": gs})))
json.dump(dict(window_s=WINDOW_S, items=l1_items), open(os.path.join(B, f"{PART}_l1.json"), "w"), indent=1)

json.dump(dict(note=__doc__.split("\n")[0], items=out), open(os.path.join(B, f"train_sft_{VER}.json"), "w"), indent=1,
          ensure_ascii=False)
for t in ("L1", "L2", "L3"):
    xs = [x for x in out if x["task"] == t]
    empty = sum(json.loads(x["answer"]) in ([], {"gestures": []}) for x in xs)
    print(t, len(xs), "items,", empty, "empty answers")
print("L1 videos", len({x["video"] for x in l1_items}), "| L3 videos", len({x["video"] for x in l3_items}),
      "| train videos", len(videos))
