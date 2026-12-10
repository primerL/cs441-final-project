"""CS 441 course-project test set (2026-12-08): scene-level social triplets (who -> gesture -> to whom) on the
expansion test clips only. These are videos we collected from YouTube and labeled ourselves; the original SocialGesture
videos are a published ML dataset, which the course does not allow for the final evaluation, so none is in here.

Task = the scene-centric one (make_bench_l2.py): the model gets a short clip only and lists every social gesture.
The question is read from test_l2_v2.json, so the wording is the one the fine-tuned models were trained on.

Labels = the human-checked labels in check_labels.json (as make_bench_l1.py), the four social classes, only videos
whose every subject is fully checked. Differences from the original-annotation clips, all because of how these
labels were made:
  - Only the subjects each checker picked have labels. Other boxed people are still drawn (they can be receivers);
    their IDs are listed in "ungraded_who" and the judge drops predictions made by them (no hit, no false positive).
  - A social piece the checker marked wrong without a fix (status "unclear"), or whose subject has a box in under
    MIN_BOXED of its frames, goes to "ignore": not required, not penalized.
  - Receiver: graded when the label names one ("none" = graded as []), not graded when the label has no receiver
    field, names a person without a box ("no-ID"), or a receiver boxed in under MIN_BOXED of the gesture's frames.
  - No object yes/no label exists: reference "object" is None and the judge does not grade it.
Clips as in make_bench_l2.py: each gesture padded by PAD, overlapping ones share a clip, widened to MIN_LEN without
reaching a gesture outside. Negatives: one per positive clip, lengths drawn from the positive lengths, at least
NEG_GAP from every social piece, not on a suspected-gesture / unclear piece, only frames where every subject is
labeled and at least one person is boxed.
Frames are reader indices at 5 fps, 0-based (check_labels.json), unlike the 1-based original annotations.
Usage (on the server, where check_labels.json is current and the videos are):
    python make_bench_cs441.py           -> ../data/bench/test_cs441_v0.json (+ _tracks.json)
    python make_bench_cs441.py --render  -> ../data/bench/clips_test_cs441_v0/ (no audio: models get frames)
Fine-tuning clips (2026-12-08): BENCH_SIDE=train builds train_cs441_v0.json the same way from the expansion TRAIN
clips (no source shared with the test clips). Their labels are the Gemini stage-2 labels (build_check_pack.units_of),
not human-checked, for every participant; make_train_sft_cs441.py turns them into training items.
    python run_bench_l2.py <model> ../data/bench/test_cs441_v0.json frames ; python judge_l2.py <answers> <bench>
"""
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from gt_vs_video import short_id
from make_bench_l1 import MIN_BOXED, SOCIAL, receivers

S = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(S, "..", "data")
BENCH = os.path.join(D, "bench")
SIDE = os.environ.get("BENCH_SIDE", "test")       # train: clips for fine-tuning, from the expansion TRAIN clips
OUT = os.path.join(BENCH, f"{SIDE}_cs441_v0.json")
TRACKS = OUT.replace(".json", "_tracks.json")
CLIPS = os.path.join(BENCH, f"clips_{SIDE}_cs441_v0")
FPS, PAD, MIN_LEN, NEG_GAP = 5, 5, 25, 5


def sources():
    """{video: {subjects, labels: {person: [pieces]}, tracks: {person: [[frame, x0, y0, x1, y1]]}, n_frames}}"""
    new = json.load(open(os.path.join(D, "split_v3_proposal.json")))["new_clips"]
    if SIDE == "test":
        d = json.load(open(os.path.join(S, "check_labels.json")))["videos"]
        return {v: d[v] for v in sorted(d) if new.get(v) == "test"}
    from build_check_pack import TAG, units_of
    from gt_vs_video import boxes_fn
    out = {}
    for v in sorted(v for v, s in new.items() if s == SIDE):
        f = os.path.join(S, f"lab2_{v}_{TAG}.json")
        if not os.path.exists(f):
            continue
        units = units_of(v, json.load(open(f))["items"])
        n, bx, tracks, labels = max(u["end"] for u in units) + 1, boxes_fn(v), {}, {}
        for fr in range(n):
            for p, b in bx(fr).items():
                if p[0] == "P":
                    tracks.setdefault(p, []).append([fr, *(round(c) for c in b)])
        for u in units:
            labels.setdefault(u["person"], []).append(dict(u, status="gemini"))
        out[v] = dict(subjects=sorted(labels, key=lambda p: int(p[1:])), labels=labels, tracks=tracks, n_frames=n)
    return out


def build():
    random.seed(0)
    d = sources()
    question = json.load(open(os.path.join(BENCH, "test_l2_v2.json")))["items"][0]["question"]
    items, tracks, free, not_ready, C = [], {}, {}, [], Counter()
    for v in sorted(d):
        x = d[v]
        labels = {p: x["labels"].get(p, []) for p in x["subjects"]}
        if not all(ps and all(q["status"] != "unchecked" for q in ps) for ps in labels.values()):
            not_ready.append(v)
            continue
        n = x["n_frames"]
        tracks[v] = drawn = {k: t for k, t in x["tracks"].items() if k[0] == "P"}
        boxed = {k: {t[0] for t in tr} for k, tr in drawn.items()}
        cover = lambda k, q: sum(f in boxed.get(k, ()) for f in range(q["start"], q["end"] + 1)) / (q["end"] - q["start"] + 1)
        gs, soft = [], []
        for p, ps in labels.items():
            for q in ps:
                if q["label"] in SOCIAL:
                    gs.append(dict(q, who=p, scored=q["status"] != "unclear" and cover(p, q) >= MIN_BOXED))
                elif q["label"] == "suspected-gesture" or q["status"] == "unclear":
                    soft.append((q["start"], q["end"]))
        gs.sort(key=lambda g: (g["start"], g["end"]))
        groups = []
        for g in gs:
            a, b = max(0, g["start"] - PAD), min(n - 1, g["end"] + PAD)
            if groups and a <= groups[-1][1]:
                groups[-1][1] = max(groups[-1][1], b)
                groups[-1][2].append(g)
            else:
                groups.append([a, b, [g]])
        for gr in groups:                         # widen to MIN_LEN without touching a gesture of another clip
            a, b, _ = gr
            lo = max([0] + [g["end"] + 1 for g in gs if g["end"] < a])
            hi = min([n - 1] + [g["start"] - 1 for g in gs if g["start"] > b])
            need = MIN_LEN - (b - a + 1)
            if need > 0:
                a, b = max(lo, a - need // 2), min(hi, b + need - need // 2)
                a = max(lo, a - max(0, MIN_LEN - (b - a + 1)))
                b = min(hi, b + max(0, MIN_LEN - (b - a + 1)))
                gr[0], gr[1] = a, b
        # frames a negative clip may use
        labeled = [{f for q in ps for f in range(q["start"], q["end"] + 1)} for ps in labels.values()]
        any_box = set().union(*boxed.values())
        ok = [f in any_box and all(f in c for c in labeled) for f in range(n)]
        for a, b in [(g["start"] - NEG_GAP, g["end"] + NEG_GAP) for g in gs] + soft + [(a, b) for a, b, _ in groups]:
            for f in range(max(0, a), min(n - 1, b) + 1):
                ok[f] = False
        free[v] = ok
        for c0, c1, gg in groups:
            sec = lambda f: round((f - c0) / FPS, 1)
            out, ign = [], []
            for g in gg:
                e = {"who": g["who"], "gesture": g["label"], "start": sec(g["start"]), "end": sec(g["end"] + 1),
                     "frames": [g["start"], g["end"]], "status": g["status"], "desc": g.get("desc"), "to_raw": g["toward"]}
                if not g["scored"]:
                    ign.append(e)
                    continue
                to = receivers(g["toward"])
                graded = g["toward"] not in (None, "", "?") and "no-ID" not in to and \
                    all(cover(r, g) >= MIN_BOXED for r in to if r[0] == "P")
                out.append({**e, "to": to, "receiver_required": graded, "object": None, "switching": "->" in (g["toward"] or ""),
                            "receiver_status": "none" if not to else "out_of_frame" if to == ["out of frame"] else "person/camera"})
            if not out:                            # nothing gradable in it
                C["clips dropped: every gesture ignored"] += 1
                continue
            items.append({"id": "", "video": v, "window": [c0, c1], "duration": round((c1 - c0 + 1) / FPS, 1),
                          "clip": f"{short_id(v)}_{c0:05d}_{c1:05d}.mp4", "subjects": x["subjects"],
                          "ungraded_who": sorted(set(drawn) - set(x["subjects"])),
                          "gestures": out, "ignore": ign, "negative": False})

    # negatives: one per positive clip, length drawn from the positive lengths, placed uniformly over all free positions
    n_pos = len(items)
    lengths = [x["window"][1] - x["window"][0] + 1 for x in items]
    for _ in range(n_pos):
        for _try in range(50):
            L = random.choice(lengths)
            starts = []
            for v, ok in free.items():
                run = 0                            # free frames ending at f
                for f, o in enumerate(ok):
                    run = run + 1 if o else 0
                    if run >= L:
                        starts.append((v, f - L + 1))
            if starts:
                break
            C["negative lengths redrawn (no room)"] += 1
        else:
            C["negatives not placed"] += 1
            continue
        v, c0 = random.choice(starts)
        c1 = c0 + L - 1
        free[v][c0:c1 + 1] = [False] * L
        items.append({"id": "", "video": v, "window": [c0, c1], "duration": round(L / FPS, 1),
                      "clip": f"{short_id(v)}_{c0:05d}_{c1:05d}.mp4", "subjects": d[v]["subjects"],
                      "ungraded_who": sorted(set(tracks[v]) - set(d[v]["subjects"])),
                      "gestures": [], "ignore": [], "negative": True})
    items.sort(key=lambda x: (x["video"], x["window"][0]))
    for k, x in enumerate(items):
        x["id"] = f"CS_{k:05d}"
        x["question"] = question
        x["reference"] = [{"who": g["who"], "gesture": g["gesture"], "to": g["to"] if g["receiver_required"] else None,
                           "object": None, "start": g["start"], "end": g["end"]} for g in x["gestures"]]

    json.dump({"videos": sorted(tracks), "not_ready": not_ready, "fps": FPS, "pad_frames": PAD, "min_len_frames": MIN_LEN,
               "neg_gap_frames": NEG_GAP, "notes": dict(C), "items": items}, open(OUT, "w"), indent=1, ensure_ascii=False)
    json.dump(tracks, open(TRACKS, "w"), separators=(",", ":"))

    G = [g for x in items for g in x["gestures"]]
    print(OUT)
    print("videos", len(tracks), "| not fully checked, left out:", not_ready)
    print("gestures", len(G), dict(Counter(g["gesture"] for g in G)), "| ignored", sum(len(x["ignore"]) for x in items))
    print("receiver graded", dict(Counter(g["receiver_required"] for g in G)),
          "| status", dict(Counter(g["receiver_status"] for g in G if g["receiver_required"])),
          "| several receivers", sum(len(g["to"]) > 1 for g in G if g["receiver_required"]))
    for tag, xs in (("positive", [x for x in items if not x["negative"]]), ("negative", [x for x in items if x["negative"]]),
                    ("all", items)):
        L = sorted(x["duration"] for x in xs)
        print(tag, "clips", len(xs), "| duration s: median", L[len(L) // 2], "p90", L[9 * len(L) // 10], "max", L[-1],
              "| >30 s", sum(l > 30 for l in L), "| total min", round(sum(L) / 60, 1))
    print("gestures per positive clip", dict(sorted(Counter(min(len(x["gestures"]), 6) for x in items if not x["negative"]).items())))
    print("clips with ungraded people drawn", sum(bool(x["ungraded_who"]) for x in items), "|", dict(C))


def render(job):
    """every clip of one video: the frame with each P box and ID, the time inside the clip in the strip below (the
    look of render_bench_clips.py), no audio"""
    import imageio.v2 as iio2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from render_bench_clips import BAR_H, COLORS, FONTS, video_path
    v, wins, tracks = job
    font = ImageFont.truetype(os.path.join(FONTS, "Helvetica.ttc"), 18)
    font_bar = ImageFont.truetype(os.path.join(FONTS, "Helvetica.ttc"), 22)
    boxes = {}
    for k, t in tracks.items():
        for f, *b in t:
            boxes.setdefault(f, {})[k] = b
    reader = iio2.get_reader(video_path(v), format="ffmpeg")
    done = 0
    for c0, c1, clip in wins:
        out = os.path.join(CLIPS, clip)
        if os.path.exists(out):
            continue
        part = out.replace(".mp4", ".part.mp4")
        wr = iio2.get_writer(part, fps=FPS, codec="libx264", quality=None, macro_block_size=1, ffmpeg_params=["-crf", "23"])
        last = None
        for f in range(c0, c1 + 1):
            try:
                img = Image.fromarray(reader.get_data(f)).convert("RGB")
                last = img
            except IndexError:
                img = last.copy()
            d = ImageDraw.Draw(img)
            for p, b in sorted(boxes.get(f, {}).items()):
                c = COLORS[(int(p[1:]) - 1) % len(COLORS)]
                d.rectangle(b, outline=c, width=3)
                x, y = max(0, b[0]), max(0, b[1])
                d.rectangle([x, y, x + d.textlength(p, font=font) + 8, y + 22], fill=c)
                d.text((x + 4, y + 1), p, fill=(0, 0, 0) if sum(c) > 380 else (255, 255, 255), font=font)
            canvas = Image.new("RGB", (img.size[0], img.size[1] + BAR_H), (0, 0, 0))
            canvas.paste(img, (0, 0))
            ImageDraw.Draw(canvas).text((8, img.size[1] + 6), f"{(f - c0) / FPS:.1f} s", fill=(255, 255, 0), font=font_bar)
            wr.append_data(np.asarray(canvas))
        wr.close()
        os.replace(part, out)
        done += 1
    return v, done


if __name__ == "__main__":
    if "--render" in sys.argv:
        items = json.load(open(OUT))["items"]
        tracks = json.load(open(TRACKS))
        jobs = {}
        for x in items:
            jobs.setdefault(x["video"], []).append((*x["window"], x["clip"]))
        os.makedirs(CLIPS, exist_ok=True)
        with ProcessPoolExecutor(8) as ex:
            for v, n in ex.map(render, [(v, sorted(w), tracks[v]) for v, w in jobs.items()]):
                print(v, n, flush=True)
        print(CLIPS, len(os.listdir(CLIPS)))
    else:
        build()
