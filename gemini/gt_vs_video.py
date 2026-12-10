"""Original annotation vs video-mode all-class labels (label_all.py --video, one or more chunk lengths).

GT 1-frame tails (a frame tagged right after a segment's "end frame", split off by
extract_segments.py) are merged back into the segment they follow.
Outputs, in viz_all/gt_vs_<preset>/:
  data.json                        per window: per-person GT / per-model runs, GT instance table,
                                   directed instances of any model with no GT
  <win>/full.mp4                   whole window, panels GT | each model, timeline strip
  <win>/gt_NN.mp4, <win>/extra_NN.mp4   one clip per GT instance / per extra instance (+-2 s)
Usage: python gt_vs_video.py [--preset=chunks|prompt|full152|split|extras190] [--no-render] [--extras-only]
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter

import imageio.v2 as iio2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare_all import CLASSES, DIRECTED, WINDOWS, segs_all


def short_id(v, n=40):
    """File-name tag for video v. Names cut to n characters get a hash of the full name: sibling videos
    (..._Game2 / ..._Game4) share long prefixes and once overwrote each other's inputs."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", v)
    return s if len(s) <= n else f"{s[:n]}_{hashlib.md5(v.encode()).hexdigest()[:6]}"

S = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(S, "..", ".."))   # social_ai/: videos, gemini.md (same layout locally and on the cluster)
FONTS = "/System/Library/Fonts" if os.path.isdir("/System/Library/Fonts") else os.path.join(ROOT, "fonts")   # cluster: copies of the macOS fonts
# label_all.py --video runs to compare: (key, output-file suffix, panel title), by preset
PRESETS = {"chunks": [("video", "_video", "视频 3 秒段"), ("video10", "_video_c50h10", "视频 10 秒段")],
           "prompt": [("video10", "_video_c50h10", "10 秒段 旧提示"), ("video10p2", "_video_c50h10_p2", "10 秒段 新提示")],
           "full152": [("video10p2", "_video_c50h10_p2", "视频模式 10 秒段 新提示")],
           "split": [("video10p2", "_video_c50h10_p2", "全类别一次标"), ("split", "_video_c50h10_p3", "分开标")],
           # a full file-name pattern instead of a suffix: label_proposals.py (social-only) outputs
           "extras190": [("frames", "labels_{v}.json", "只标社交 帧模式"), ("video", "labels_{v}_video.json", "只标社交 视频模式")]}
PRESET_WINDOWS = {"full152": [("152_1", 0, 272.2)],             # default: compare_all.WINDOWS
                  "split": [("152_1", 0, 272.2)] + [w for w in WINDOWS if w[0] != "152_1"],
                  "extras190": [("190_1", 0, 366.2)]}
PRESET = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--preset=")), "chunks")
MODELS = PRESETS[PRESET]
OUT = os.path.join(S, "viz_all", f"gt_vs_{PRESET}")
WINS = PRESET_WINDOWS.get(PRESET, WINDOWS)
SHORT = {"152_1": "152_1", "clip_1_0_300_Group_Play_Therapy-_Siblings_not_clients": "playtherapy",
         "Retrovision  ONE NIGHT ULTIMATE WEREWOLF  Retro 7_Game1": "retrovision"}
W, H = 640, 360
FPS = 5
PAD = 10                     # clip context, frames (2 s) on each side
BRIDGE = 2                   # video-mode runs of one directed class with gaps <= BRIDGE are one instance
# social classes saturated, non-social muted so the social comparison stands out
COLORS = {"pointing": (217, 65, 47), "showing": (232, 144, 28), "giving": (184, 51, 154), "reaching": (123, 79, 214),
          "co-speech": (143, 185, 230), "expressive": (140, 207, 203), "manipulation": (172, 207, 152),
          "self-touch": (214, 200, 160), "still": (222, 225, 230), "not-visible": (196, 200, 207),
          "missed-social": (60, 64, 76),     # split pipeline: social gesture the first pass did not list
          "no-gesture": (222, 225, 230),     # prompt v4+: still and not-visible merged
          "non-directed": (176, 168, 214)}   # social-only pipeline (label_proposals.py)
# results from earlier prompts are shown with the merged class too
MERGED = {"still": "no-gesture", "not-visible": "no-gesture"}
SHOWN_CLASSES = DIRECTED + ("non-directed", "co-speech", "expressive", "manipulation", "self-touch", "no-gesture", "missed-social")
CJK = os.path.join(FONTS, "Hiragino Sans GB.ttc")
FONT_S = ImageFont.truetype(CJK, 12)
FONT = ImageFont.truetype(CJK, 14)
FONT_B = ImageFont.truetype(CJK, 16)
INK, MUTED_INK, PAPER, RULE = (27, 30, 36), (110, 116, 128), (255, 255, 255), (228, 231, 236)


def merge_tails(segs):
    key = lambda s: (s["video_id"], s["person_id"], s["gesture"])
    out, by_end = [], {}
    for s in sorted(segs, key=lambda s: (s["video_id"], s["person_id"], s["start_frame"])):
        prev = by_end.get((key(s), s["start_frame"] - 1))
        if s["start_frame"] == s["end_frame"] and prev is not None:
            prev["end_frame"] = s["end_frame"]; prev["tail"] = True
            by_end[(key(s), s["end_frame"])] = prev
            continue
        s = dict(s, tail=False)
        out.append(s); by_end[(key(s), s["end_frame"])] = s
    return out


GT_ALL = merge_tails(segs_all)


def gt_receivers(s):
    """Per frame receiver from the representative frames: the latest one at or before f
    (the first one before it), so a target switch shows up when it happens."""
    reps = sorted(s.get("representative_frames") or [], key=lambda r: r["frame"])
    name = lambda r: ",".join([f"P{x}" for x in r.get("target_person_ids") or []] +
                              (["camera"] if r.get("target_person_camera") else [])) or "?"
    out = {}
    for f in range(s["start_frame"], s["end_frame"] + 1):
        before = [r for r in reps if r["frame"] <= f]
        out[f] = name(before[-1] if before else reps[0]) if reps else "?"
    return out


def window(v, t0, t1):
    path = lambda suf: suf.format(v=v) if "{" in suf else f"all_{v}_{t0}-{t1}{suf}.json"
    Ls = {k: json.load(open(os.path.join(S, path(suf)))) for k, suf, _ in MODELS}
    f0 = Ls[MODELS[0][0]].get("f0", int(t0 * FPS) + 1)
    f1 = Ls[MODELS[0][0]].get("f1", int(t1 * FPS))
    fws = {k: {int(f): x for f, x in L["framewise"].items()} for k, L in Ls.items()}
    G = [s for s in GT_ALL if s["video_id"] == v and s["start_frame"] <= f1 and s["end_frame"] >= f0]
    gt = {}                                  # frame -> person -> (gesture, receiver)
    for s in G:
        rc = gt_receivers(s)
        for f in range(max(f0, s["start_frame"]), min(f1, s["end_frame"]) + 1):
            gt.setdefault(f, {})[f"P{s['person_id']}"] = (s["gesture"], rc[f])
    people = sorted({p for fw in fws.values() for per in fw.values() for p in per} | {p for per in gt.values() for p in per},
                    key=lambda x: (x[0], int(x[1:])))

    def runs(get):
        out = []
        for f in range(f0, f1 + 1):
            c, r = get(f)
            if c and out and out[-1]["c"] == c and out[-1]["r"] == r and out[-1]["e"] == f - 1:
                out[-1]["e"] = f
            elif c:
                out.append({"c": c, "r": r, "s": f, "e": f})
        return out

    def ent(k, f, p):
        e = (fws[k].get(f) or {}).get(p, {})
        c = e.get("class") or e.get("gesture")    # label_proposals.py files use "gesture"
        return dict(e, **{"class": MERGED.get(c, c)}) if c else e
    rows = {}
    for p in people:
        rows[p] = {"gt": runs(lambda f: (gt.get(f) or {}).get(p) or (None, None))}
        for k, _, _ in MODELS:
            rows[p][k] = runs(lambda f: (ent(k, f, p).get("class"), ent(k, f, p).get("receiver")))
    # ---- GT instance table: per model what it labeled during the instance ----
    table = []
    for i, s in enumerate(sorted(G, key=lambda s: (s["start_frame"], s["person_id"]))):
        p = f"P{s['person_id']}"
        fr = range(max(f0, s["start_frame"]), min(f1, s["end_frame"]) + 1)
        rc = gt_receivers(s)
        row = {"id": f"gt_{i:02d}", "person": p, "gesture": s["gesture"], "s": s["start_frame"], "e": s["end_frame"],
               "tail": s["tail"], "n": len(fr), "models": {}}
        for k, _, _ in MODELS:
            got = Counter(ent(k, f, p).get("class", "-") for f in fr)
            anyd = sum(n for c, n in got.items() if c in DIRECTED)
            recv = [{"frame": r["frame"], "gt": rc[r["frame"]],
                     "video": ent(k, r["frame"], p).get("receiver") or ent(k, r["frame"], p).get("class", "-")}
                    for r in s.get("representative_frames") or [] if f0 <= r["frame"] <= f1]
            row["models"][k] = {"dist": dict(got.most_common()), "receivers": recv,
                                "status": "match" if got.get(s["gesture"]) else ("other directed" if anyd else "missed")}
        table.append(row)
    # ---- directed instances of any model with no GT for that person at that time ----
    extra = []
    for k, _, _ in MODELS:
        for p in people:
            cur = None
            for f in range(f0, f1 + 2):
                e = ent(k, f, p)
                c = e.get("class") if e.get("class") in DIRECTED else None
                if c and cur and c == cur["c"] and f - cur["e"] <= BRIDGE + 1:
                    cur["e"] = f; cur["r"].append(e.get("receiver"))
                else:
                    if cur and (not c or c != cur["c"]):
                        extra.append(cur); cur = None
                    if c and not cur:
                        cur = {"model": k, "person": p, "c": c, "s": f, "e": f, "r": [e.get("receiver")]}
            if cur:
                extra.append(cur)
    extra = [x for x in extra if not any(f"P{s['person_id']}" == x["person"] and s["start_frame"] <= x["e"]
                                         and s["end_frame"] >= x["s"] for s in G)]
    # one case per place: overlapping instances of the same person from different models are merged
    merged = []
    for x in sorted(extra, key=lambda x: (x["person"], x["s"])):
        d = {"model": x["model"], "gesture": x["c"], "receiver": Counter(x["r"]).most_common(1)[0][0], "s": x["s"], "e": x["e"]}
        m = merged[-1] if merged else None
        if m and m["person"] == x["person"] and x["s"] <= m["e"] + BRIDGE + 1:
            m["e"] = max(m["e"], x["e"]); m["detail"].append(d)
        else:
            merged.append({"person": x["person"], "s": x["s"], "e": x["e"], "detail": [d]})
    extra = [{"id": f"extra_{i:02d}", "model": "+".join(dict.fromkeys(d["model"] for d in x["detail"])),
              "person": x["person"], "gesture": x["detail"][0]["gesture"], "s": x["s"], "e": x["e"],
              "receiver": x["detail"][0]["receiver"], "detail": x["detail"]}
             for i, x in enumerate(sorted(merged, key=lambda x: (x["s"], x["person"])))]
    return {"id": v, "short": SHORT.get(v, v), "t0": t0, "t1": t1, "f0": f0, "f1": f1, "people": people, "rows": rows,
            "table": table, "extra": extra}, fws, gt


def boxes_fn(v):
    tracks, name = track_namer(v)
    return lambda f: {name(tid, f): b for tid, b in tracks["frames"].get(str(f - 1), {}).items()}


def track_namer(v):
    """(tracks, name): name(track id, annotation frame) -> "P<id>" (or "T<track id>" when unaligned)."""
    tracks = json.load(open(next(p for p in (os.path.join(S, f"tracks_full_{v}.json"),
                                             os.path.join(S, "..", "data", "tracks", f"{v}.json"),
                                             os.path.join(S, "..", "data", "tracks_expansion", f"{v}.json")) if os.path.exists(p))))
    align = json.load(open(os.path.join(S, "align_152.json") if v == "152_1" else os.path.join(S, "..", "data", "id_alignment.json")))
    t2p = {tid: f"P{p}" for p, x in (align.get(v) or {}).get("mapping", {}).items() for tid in x["track_ids"]}
    part = os.path.join(S, "..", "data", "participants_expansion.json")
    if not t2p and os.path.exists(part):     # expansion clip: no annotation; the participants (select_participants.py)
        t2p = {tid: f"P{tid}" for tid in (json.load(open(part)).get(v) or {}).get("participants", [])}   # are P<track id>
    manual = os.path.join(S, "..", "data", "id_alignment_manual.json")    # fixed by hand: person ID -> track IDs,
    fix = (json.load(open(manual)).get(v) or {}) if os.path.exists(manual) else {}  # or a track's frames f0..f1 only
    t2p.update({tid: f"P{p}" for p, tids in fix.get("mapping", {}).items() for tid in tids})
    ranges = [(r["track"], f"P{r['person']}", *r["frames"]) for r in fix.get("ranges", [])]
    name = lambda tid, f: next((p for t, p, f0, f1 in ranges if t == tid and f0 <= f <= f1), None) or t2p.get(tid, f"T{tid}")
    return tracks, name


def pill(dd, x, y, txt, bg, fg, font):
    tw = dd.textlength(txt, font=font)
    h = font.size + 8
    x = int(min(max(2, x), W - tw - 14))
    y = int(min(max(2, y), H - h - 2))
    dd.rounded_rectangle([x, y, x + tw + 12, y + h], radius=4, fill=bg)
    dd.text((x + 6, y + 3), txt, fill=fg, font=font)


def panel(base, f, boxes, labels, title, focus=None):
    """labels: person -> (class, receiver). Social gestures get a colored box and label; non-social
    classes only a small translucent tag; unlabeled people just their id."""
    img = base.convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dd = ImageDraw.Draw(ov)
    for p, b in sorted(boxes.items(), key=lambda x: x[0] == focus):
        c, r = labels.get(p, (None, None))
        if c in DIRECTED:
            col = COLORS[c] + (255 if not focus or p == focus else 150,)
            dd.rectangle(b, outline=col, width=4 if p == focus else 3)
            pill(dd, b[0] + 3, b[1] + 3, f"{p}  {c}" + (f" → {r}" if r else ""), col, (255, 255, 255, 255), FONT_B)
        elif c:
            pill(dd, b[0] + 3, b[1] + 3, f"{p} · {c}", (20, 22, 28, 150), (235, 237, 240, 255), FONT_S)
        else:
            pill(dd, b[0] + 3, b[1] + 3, p, (20, 22, 28, 110), (220, 222, 226, 255), FONT_S)
    out = Image.alpha_composite(img, ov).convert("RGB")
    d2 = ImageDraw.Draw(out)
    tw = d2.textlength(title, font=FONT_B)
    d2.rounded_rectangle([8, H - 34, 8 + tw + 16, H - 8], radius=5, fill=INK)
    d2.text((16, H - 31), title, fill=PAPER, font=FONT_B)
    ts = f"{f / 5:.1f} s · 帧 {f}"
    tw = d2.textlength(ts, font=FONT)
    d2.rounded_rectangle([W - tw - 24, H - 34, W - 8, H - 8], radius=5, fill=(0, 0, 0))
    d2.text((W - tw - 16, H - 30), ts, fill=PAPER, font=FONT)
    return out


SEP = 8                      # white gap between panels
FW = (1 + len(MODELS)) * W + len(MODELS) * SEP


def strip_img(win, people, a, b):
    """Timeline for frames a..b: per person a GT row and one row per model; returns (image, x_of)."""
    tracks = [("gt", "原标注")] + [(k, name) for k, _, name in MODELS]
    ROW, GAP, LEFT, TOP = 14, 12, 104, 10
    ph = len(tracks) * (ROW + 4)
    h = TOP + len(people) * (ph + GAP) + 54
    h += h % 2
    im = Image.new("RGB", (FW, h), PAPER)
    d = ImageDraw.Draw(im)
    n = b - a + 1
    x_of = lambda f: LEFT + (f - a) * (FW - LEFT - 16) / n
    t0, t1 = (a - 1) / 5, b / 5
    step = 10 if n > 100 else 1
    for s in range(int(np.ceil(t0 / step) * step), int(t1) + 1, step):
        x = x_of(s * 5 + 1)
        d.line([x, TOP - 4, x, h - 46], fill=RULE, width=1)
        d.text((min(x - 10, FW - 44), h - 44), f"{s}s", fill=MUTED_INK, font=FONT_S)
    for i, p in enumerate(people):
        y = TOP + i * (ph + GAP)
        d.text((8, y + ph / 2 - 10), p, fill=INK, font=FONT_B)
        for j, (k, name) in enumerate(tracks):
            yy = y + j * (ROW + 4)
            d.text((40, yy - 1), name, fill=MUTED_INK, font=FONT_S)
            d.rectangle([LEFT, yy, FW - 16, yy + ROW], fill=(245, 246, 248))
            for r in win["rows"][p][k]:
                if r["e"] < a or r["s"] > b:
                    continue
                x0 = x_of(max(a, r["s"]))
                d.rectangle([x0, yy, max(x0 + 1, x_of(min(b, r["e"]) + 1) - 1), yy + ROW], fill=COLORS[r["c"]])
    # legend: social first, then the muted non-social classes
    x, y = LEFT, h - 24
    for c in COLORS:
        if c == "co-speech":
            x += 14
        d.rectangle([x, y + 2, x + 11, y + 13], fill=COLORS[c])
        d.text((x + 15, y - 1), c, fill=INK if c in DIRECTED else MUTED_INK, font=FONT_S)
        x += 26 + d.textlength(c, font=FONT_S)
    return im, x_of


def render(win, fws, gt):
    v, f0, f1 = win["id"], win["f0"], win["f1"]
    boxes = boxes_fn(v)
    reader = iio2.get_reader(os.path.join(ROOT, "socialgesture_video", f"{v}.mp4"), format="ffmpeg")
    d = os.path.join(OUT, win["short"]); os.makedirs(d, exist_ok=True)
    gl = lambda f: dict(gt.get(f) or {})
    cls = lambda e: MERGED.get(e.get("class") or e.get("gesture"), e.get("class") or e.get("gesture"))
    ml = lambda k, f: {p: (cls(e), e.get("receiver") if cls(e) in DIRECTED else None) for p, e in (fws[k].get(f) or {}).items()}
    frames = {}

    def pic(f):
        if f not in frames:
            try:
                frames[f] = Image.fromarray(reader.get_data(f)).convert("RGB")
            except IndexError:                     # last annotation frame can be past the decoded end
                frames[f] = pic(f - 1)
        return frames[f]

    def write(path, a, b, people, focus=None):
        strip, x_of = strip_img(win, people, a, b)
        sh = strip.size[1]
        wr = iio2.get_writer(path, fps=5, codec="libx264", quality=None, ffmpeg_params=["-crf", "24"], macro_block_size=1)
        for f in range(a, b + 1):
            fr = Image.new("RGB", (FW, H + sh), PAPER)
            fr.paste(panel(pic(f), f, boxes(f), gl(f), "原标注", focus), (0, 0))
            for j, (k, _, name) in enumerate(MODELS, 1):
                fr.paste(panel(pic(f), f, boxes(f), ml(k, f), name, focus), (j * (W + SEP), 0))
            st = strip.copy()
            ImageDraw.Draw(st).line([x_of(f + 0.5), 4, x_of(f + 0.5), sh - 48], fill=INK, width=2)
            fr.paste(st, (0, H))
            wr.append_data(np.asarray(fr))
        wr.close()

    write(os.path.join(d, "full.mp4"), f0, f1, win["people"])
    for row in (win["extra"] if "--extras-only" in sys.argv else win["table"] + win["extra"]):
        write(os.path.join(d, row["id"] + ".mp4"), max(f0, row["s"] - PAD), min(f1, row["e"] + PAD),
              [row["person"]], focus=row["person"])
    frames.clear()
    print("rendered", d, len(win["table"]) + len(win["extra"]) + 1, "videos", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {"classes": SHOWN_CLASSES, "directed": DIRECTED, "models": [[k, name] for k, _, name in MODELS], "windows": []}
    for v, t0, t1 in WINS:
        win, fws, gt = window(v, t0, t1)
        data["windows"].append(win)
        for k, _, _ in MODELS:
            st = Counter(r["models"][k]["status"] for r in win["table"])
            print(f"{win['short']} {k}: {len(win['table'])} GT instances {dict(st)}, "
                  f"{sum(k in x['model'].split('+') for x in win['extra'])} extra")
        if "--no-render" not in sys.argv:
            render(win, fws, gt)
    json.dump(data, open(os.path.join(OUT, "data.json"), "w"))


if __name__ == "__main__":
    main()
