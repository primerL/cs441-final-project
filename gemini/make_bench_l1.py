"""Build the L1 test items (user, 2026-11-11): given the WHOLE video and one subject (a person the checker picked in
step 1), list every gesture of that subject over the whole video, with the receiver of social gestures. The video
shows every numbered person's box and ID (user, 2026-11-11: needed to name whom a gesture is for), so the subjects of
one video share one rendered clip.

Ground truth = the human-checked labels in check_labels.json (fix_from_checks.py + build_checked_labels.py), only
for subjects whose every unit was checked. Release labels (user, 2026-11-11): no-gesture is not listed; suspected-gesture
and unclear pieces (checker said wrong without a fix) count as no gesture; so does occluded-gesture (user, 2026-11-12:
the paper uses 9 classes). The full labels of these subjects (every
class and status, with descriptions and receivers) are kept as a backup next to the release file.
Only videos whose every subject is fully checked (user, 2026-11-11). Gestures whose subject is boxed in under half of
their frames go to "ignore" (neither required nor penalized), receivers boxed in under half get to_scored=False.
Frames of the video where the subject has no unit at all (spans left out of the check: off-view shots, title cards)
are listed under "unlabeled"; how scoring treats them is not decided yet.
Question wording and class definitions = the check page definitions.
Question bank ahead of the check (user, 2026-11-12: scoring comes last): every test video gets its items now, so models
can answer while the check goes on. checked=False items have no ground truth yet (gestures/ignore/unlabeled empty) and
are skipped by judge_l1.py; their subjects are the ones picked in step 1, or every person step 1 offers while nobody
is picked (items of persons the checker does not pick are dropped later).
Item IDs are kept across refreshes (models' answers are keyed by them): a (video, subject) already in the previous
test_l1_v0.json keeps its ID, a new one gets the next free number.
Usage: python make_bench_l1.py  -> ../data/bench/test_l1_v0.json, ../data/bench/l1_labels_full_v0.json,
       then python make_bench_l1.py --render  -> ../data/bench/clips_test_l1_v0/L1_<video>.mp4, one per video (on the server)
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from fix_from_checks import DEFS
from gt_vs_video import short_id

S = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(S, "..", "data", "bench")
OUT = os.path.join(BENCH, "test_l1_v0.json")
FULL = os.path.join(BENCH, "l1_labels_full_v0.json")
CLIPS = os.path.join(BENCH, "clips_test_l1_v0")
SOCIAL = {"pointing", "showing", "giving", "reaching"}
MIN_BOXED = 0.5     # a gesture whose subject has a box in under half its frames is not scored (who it is cannot be
                    # seen); a receiver boxed in under half the gesture's frames is not scored either (user, 2026-11-11)
FPS = 5
NOT_LISTED = {"no-gesture", "suspected-gesture", "occluded-gesture"}
CLASSES = [k for k in DEFS if k not in NOT_LISTED]


def question(p):
    defs = "\n".join(f"- {k}: {DEFS[k]}" for k in CLASSES)
    return f"""Every numbered person in the video has a box with an ID. List every hand gesture of {p} during the whole video.
Gesture classes:
{defs}
Answer with JSON only: {{"gestures": [{{"start": seconds, "end": seconds, "gesture": class, "to": [...]}}]}}, in time order.
"to" only for {", ".join(sorted(SOCIAL))}: the IDs of the people the gesture is for, "camera" for the viewer,
"out of frame" for someone not in the picture, or [] for no particular person.
Leave out the times when {p} makes none of these gestures. The time in seconds is written under the picture."""


def receivers(t):
    """stage-2 receiver text -> [person IDs / "camera" / "out of frame"], each once, in order ("P4 (frame 191) -> P3
    (frame 209)" for a switching receiver; "none", "?" -> []; "no-ID" = a person without a box: kept, not scored)"""
    out = []
    for r in re.findall(r"P\d+|camera|out of frame|no-ID", t or ""):
        if r not in out:
            out.append(r)
    return out


def spans(frames):
    """sorted frame list -> [[first, last]] runs"""
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def build():
    d = json.load(open(os.path.join(S, "check_labels.json")))
    items, full, clips = [], {}, {}
    old = {(x["video"], x["subject"]): x["id"] for x in json.load(open(OUT))["items"]} if os.path.exists(OUT) else {}
    nxt = max([int(i[3:]) for i in old.values()] + [-1]) + 1
    videos = dict(d["videos"], **{x["video"]: dict(x, subjects=x["persons"], labels={}) for x in d["pending"]})
    tracks_of = {}
    for v, x in videos.items():
        tracks_of[v] = x["tracks"]
        labels = {p: x["labels"].get(p, []) for p in x["subjects"]}
        ready = v in d["videos"] and all(ps and all(q["status"] != "unchecked" for q in ps) for ps in labels.values())
        boxed = {k: {t[0] for t in tr} for k, tr in x["tracks"].items()}
        cover = lambda k, q: sum(f in boxed.get(k, ()) for f in range(q["start"], q["end"] + 1)) / (q["end"] - q["start"] + 1)
        n = x["n_frames"]
        for p, ps in labels.items():
            if not ready:                                    # GT comes once every subject of the video is checked
                ps = []
            covered = {f for q in ps for f in range(q["start"], q["end"] + 1)}
            gestures, ignore = [], []
            for q in ps:
                if q["label"] in NOT_LISTED or q["status"] == "unclear":
                    continue
                g = dict(start=q["start"] / FPS, end=(q["end"] + 1) / FPS, gesture=q["label"], frames=[q["start"], q["end"]],
                         desc=q.get("desc"))
                if q["label"] in SOCIAL:
                    to = receivers(q["toward"])
                    g.update(to=to, to_raw=q["toward"], to_scored="no-ID" not in to and all(cover(r, q) >= MIN_BOXED for r in to if r[0] == "P"))
                (gestures if cover(p, q) >= MIN_BOXED else ignore).append(g)
            iid = old.get((v, p))
            if iid is None:
                iid, nxt = f"L1_{nxt:04d}", nxt + 1
            clip = clips.setdefault(v, f"L1_{short_id(v)}.mp4")
            items.append(dict(id=iid, clip=clip, video=v, subject=p, checker=x["checker"], pack=x["pack"], checked=ready,
                              n_frames=n, seconds=n / FPS, question=question(p), gestures=gestures, ignore=ignore,
                              unlabeled=[[a / FPS, (b + 1) / FPS] for a, b in spans([f for f in range(n) if f not in covered])] if ready else []))
            if ready:
                full[iid] = dict(video=v, subject=p, labels=ps)
    items.sort(key=lambda x: x["id"])
    print("new items:", [x["id"] for x in items if (x["video"], x["subject"]) not in old],
          "dropped:", sorted(set(old.values()) - {x["id"] for x in items}))
    os.makedirs(BENCH, exist_ok=True)
    json.dump(dict(items=items, fps=FPS, classes=CLASSES, not_listed=sorted(NOT_LISTED) + ["unclear (status)"]),
              open(OUT, "w"), ensure_ascii=False, indent=1)
    json.dump(full, open(FULL, "w"), ensure_ascii=False)
    tracks = {clips[v]: {k: t for k, t in tracks_of[v].items() if k[0] == "P"} for v in clips}
    json.dump(tracks, open(OUT.replace(".json", "_tracks.json"), "w"), separators=(",", ":"))
    ok = [x for x in items if x["checked"]]
    print(len(items), "items in the bank,", len({x["clip"] for x in items}), "clips,", round(sum({x["clip"]: x["seconds"] for x in items}.values()) / 3600, 2), "h;")
    items = ok
    print("checked:", len(items), "items,", len({x["clip"] for x in items}), "clips,", sum(len(it["gestures"]) for it in items), "gestures,",
          sum(len(it["ignore"]) for it in items), "ignored (subject unboxed),",
          sum(not g.get("to_scored", True) for it in items for g in it["gestures"]), "receivers not scored (unboxed),",
          round(sum({it["clip"]: it["seconds"] for it in items}.values()) / 3600, 2), "h of video")


def render(job):
    """the whole video at 5 fps with every numbered person's box and ID, the time in a strip under the picture,
    original audio"""
    import subprocess
    import imageio.v2 as iio2
    import imageio_ffmpeg
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from render_bench_clips import BAR_H, COLORS, FONTS, video_path
    clip, v, n, tracks = job
    out = os.path.join(CLIPS, clip)
    if os.path.exists(out):
        return clip
    font = ImageFont.truetype(os.path.join(FONTS, "Helvetica.ttc"), 18)
    font_bar = ImageFont.truetype(os.path.join(FONTS, "Helvetica.ttc"), 22)
    boxes = {}
    for k, t in tracks.items():
        for f, *b in t:
            boxes.setdefault(f, {})[k] = b
    src = video_path(v)
    reader = iio2.get_reader(src, format="ffmpeg")
    silent = out.replace(".mp4", "_silent.mp4")
    wr = iio2.get_writer(silent, fps=FPS, codec="libx264", quality=None, macro_block_size=1, ffmpeg_params=["-crf", "23"])
    last = None
    for f in range(n):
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
        ImageDraw.Draw(canvas).text((8, img.size[1] + 6), f"{f / FPS:.1f} s", fill=(255, 255, 0), font=font_bar)
        wr.append_data(np.asarray(canvas))
    wr.close()
    part = out.replace(".mp4", ".part.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent, "-i", src,
                    "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest", part], check=True)
    os.replace(part, out)
    os.remove(silent)
    return clip


if __name__ == "__main__":
    if "--render" in sys.argv:
        items = json.load(open(OUT))["items"]
        tracks = json.load(open(OUT.replace(".json", "_tracks.json")))
        jobs = {it["clip"]: (it["clip"], it["video"], max(x["n_frames"] for x in items if x["clip"] == it["clip"]),
                             tracks[it["clip"]]) for it in items}
        os.makedirs(CLIPS, exist_ok=True)
        with ProcessPoolExecutor(16) as ex:
            for c in ex.map(render, jobs.values()):
                print(c, flush=True)
    else:
        build()
