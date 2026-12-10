"""Tool environment for one benchmark clip: what a tool-using model can look at besides the clip's frames.

Written for the Gemini probe first, kept model-agnostic so the same environment can serve GRPO rollouts later.
Times are seconds inside the clip (0 = the clip's first frame, 5 fps), like the clip's time strip.

Tools (args are JSON):
  zoom      {"who": ["P2", "P5"], "start": 1.0, "end": 2.6}
            frames of that span (at most MAX_ZOOM_FRAMES, evenly sampled) cropped to the union of those people's boxes
            (+ margin), enlarged, every person box and ID drawn.
  arm_rays  {"who": "P2", "t": 2.2}
            the frame at t with that person's arm keypoints (Sapiens2, data/pose_clean) drawn and each confidently
            seen forearm extended as a ray to the picture border; text: per arm how straight it is, which boxes the ray
            passes through, and the angle from the ray to every other person's box centre.

  hand_view {"who": "P2", "start": 1.0, "end": 2.6}            (only with hand masks, ClipEnv(..., hands=HandTable))
            per hand of that person, a strip of close-ups (at most MAX_HAND_FRAMES) centred on its Sapiens2 hand mask
            (data/hands_bench, keypoint-constrained masks only), mask outlined.
With hand masks, arm_rays also fills each hand's mask and says when a forearm hangs straight down. The ray stays the
forearm one (elbow -> index fingertip): on the probe's 184 person receivers, rays from the hand mask (centre -> farthest
pixels, wrist -> tip, elbow -> tip) or the index-finger keypoints picked the true receiver no more often (65-77 vs 67-76
by smallest angle).

Each tool returns (text, [PIL images]); a bad call returns an error text and no image (the model can retry).
"""
import json
import math
import os

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys
S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(S, "..", "gemini"))
from gt_vs_video import track_namer   # noqa: E402

ROOT = os.path.abspath(os.path.join(S, "..", ".."))
FPS = 5
MAX_ZOOM_FRAMES = 10
ZOOM_LONG_SIDE = 768
MARGIN = 0.15
KPT_THR = 0.3
FONTS = "/System/Library/Fonts" if os.path.isdir("/System/Library/Fonts") else os.path.join(ROOT, "fonts")
FONT = ImageFont.truetype(os.path.join(FONTS, "Helvetica.ttc"), 18)
COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40)]   # = clips
MAX_HAND_FRAMES = 6
HAND_TILE = 256
HAND_CONTEXT = 2.5        # crop side = this x the hand mask's longer side
MIN_HAND_CROP = 48        # px of the 640x360 frame
HANGING_DEG = 25          # forearm within this of straight down -> "hangs down"
RAYS = ("elbow_tip", "shoulder_wrist")   # arm_rays line: elbow -> index fingertip (wrist if no tip), or shoulder -> wrist
ARMS = {"right": ("right_shoulder", "right_elbow", "right_wrist", "right_forefinger4"),
        "left": ("left_shoulder", "left_elbow", "left_wrist", "left_forefinger4")}

TOOL_DOC = f"""Tools (call one at a time):
- zoom: {{"who": ["P2", "P5"], "start": 1.0, "end": 2.6}} -> close-up frames of that time span (at most {MAX_ZOOM_FRAMES}, evenly
  sampled), cropped around the listed people and enlarged. Use it to see hands, objects and small motions.
- arm_rays: {{"who": "P2", "t": 2.2}} -> the frame at that time with the person's arms (from a pose estimator) drawn and each
  forearm extended as a straight line to the picture border, plus text: how straight each arm is, which people's boxes
  the line passes through, and the angle from the line to every other person. Pose can be missing or wrong
  (occlusion, people seen from behind, overlapping people); a gesture toward the camera shows as a short, foreshortened arm."""
TOOL_DOC_SW = TOOL_DOC.replace("and each\n  forearm extended as a straight line", "and each\n  arm extended as a straight line from the shoulder through the wrist")
TOOL_DOC_HANDS = TOOL_DOC.replace("""- arm_rays: {{"who": "P2", "t": 2.2}} -> the frame at that time with the person's arms (from a pose estimator) drawn and each
  forearm extended as a straight line to the picture border""".format(), """- arm_rays: {"who": "P2", "t": 2.2} -> the frame at that time with the person's arms (from a pose estimator) and hands (from a
  hand segmenter, filled) drawn and each forearm extended as a straight line to the picture border""") + f"""
- hand_view: {{"who": "P2", "start": 1.0, "end": 2.6}} -> for each of that person's hands, a strip of close-ups of the hand over
  that time span (at most {MAX_HAND_FRAMES} frames), hand outlined. Use it to see the hand shape (index finger out, open palm,
  holding something). Only hands the segmenter is confident about are shown."""


def color(p):
    return COLORS[(int(p[1:]) - 1) % len(COLORS)]


class PoseTable:
    """probe_pose_v0.npz (extract_pose_slim.py): rows (video, track key k, track) -> keypoints."""

    def __init__(self, path):
        d = np.load(path)
        self.names = [str(n) for n in d["names"]]
        self.kpts, self.scores = d["kpts"], d["scores"].astype(np.float32)
        self.index = {(str(v), int(k), str(t)): i for i, (v, k, t) in enumerate(zip(d["video"], d["k"], d["track"]))}

    def get(self, v, f, tid):
        """{keypoint name: (x, y, score)} of track tid in annotation frame f, or None."""
        i = self.index.get((v, f - 1, str(tid)))
        if i is None:
            return None
        return {n: (*self.kpts[i, j], self.scores[i, j]) for j, n in enumerate(self.names)}


class HandTable:
    """data/hands_bench/{video}.npz (segment_hands.py --items): keypoint-constrained hand masks per (track key, track)."""

    def __init__(self, folder):
        self.folder, self.videos = folder, {}

    def load(self, v):
        if v not in self.videos:
            d = np.load(os.path.join(self.folder, f"{v}.npz"))
            idx = {}
            for i in np.flatnonzero(d["constrained"] == 1):
                idx[(int(d["k"][i]), str(d["track"][i]), "left" if d["side"][i] == 0 else "right")] = int(i)
            self.videos[v] = (d, idx)
        return self.videos[v]

    def get(self, v, f, tid, side):
        """(full-frame bool mask cropped to its box, box x0, y0, w, h) of that hand in annotation frame f, or None."""
        d, idx = self.load(v)
        i = idx.get((f - 1, str(tid), side))
        if i is None:
            return None
        x0, y0, w, h = (int(c) for c in d["box"][i])
        m = np.unpackbits(d["bits"][d["offset"][i]:d["offset"][i + 1]])[:h * w].reshape(h, w).astype(bool)
        return m, (x0, y0, w, h)


class ClipEnv:
    def __init__(self, item, pose, hands=None, ray="elbow_tip"):
        assert ray in RAYS, ray
        self.ray = ray
        self.item, self.v, self.pose, self.hands = item, item["video"], pose, hands
        self.f0, self.f1 = item["window"]
        self.tracks, self.name = track_namer(self.v)
        reader = iio.get_reader(os.path.join(ROOT, "socialgesture_video", f"{self.v}.mp4"), format="ffmpeg")
        self.frames, last = {}, None
        for f in range(self.f0, self.f1 + 1):           # same frame indexing as render_bench_clips.py
            try:
                last = reader.get_data(f)
            except IndexError:
                pass
            self.frames[f] = last
        reader.close()
        self.duration = (self.f1 - self.f0 + 1) / FPS

    # ---- helpers
    def frame_at(self, t):
        return min(max(self.f0 + round(float(t) * FPS), self.f0), self.f1)

    def boxes(self, f):
        """{P name: (box, track id)} in annotation frame f; unaligned T tracks are left out as in the clips."""
        out = {}
        for tid, b in self.tracks["frames"].get(str(f - 1), {}).items():
            p = self.name(tid, f)
            if p.startswith("P"):
                out[p] = (b, tid)
        return out

    def draw_boxes(self, img, f, scale=1.0, offset=(0, 0)):
        d = ImageDraw.Draw(img)
        for p, (b, _) in sorted(self.boxes(f).items()):
            x0, y0, x1, y1 = [(c - o) * scale for c, o in zip(b, offset * 2)]
            d.rectangle([x0, y0, x1, y1], outline=color(p), width=3)
            tw = d.textlength(p, font=FONT)
            x, y = max(0, x0), max(0, y0)
            d.rectangle([x, y, x + tw + 8, y + 22], fill=color(p))
            d.text((x + 4, y + 1), p, fill=(0, 0, 0) if sum(color(p)) > 380 else (255, 255, 255), font=FONT)
        return d

    def caption(self, img, text):
        out = Image.new("RGB", (img.width, img.height + 30), (0, 0, 0))
        out.paste(img, (0, 0))
        ImageDraw.Draw(out).text((8, img.height + 5), text, fill=(255, 255, 0), font=FONT)
        return out

    def people(self, who):
        who = [who] if isinstance(who, str) else list(who or [])
        return [w.strip().upper() if w.strip().upper().startswith("P") else "P" + w.strip() for w in map(str, who)]

    # ---- tools
    def call(self, name, args):
        try:
            if name == "zoom":
                return self.zoom(**args)
            if name == "arm_rays":
                return self.arm_rays(**args)
            if name == "hand_view" and self.hands:
                return self.hand_view(**args)
            return f"error: unknown tool {name!r} (tools: zoom, arm_rays{', hand_view' if self.hands else ''})", []
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}", []

    def zoom(self, who, start, end):
        who = self.people(who)
        a, b = sorted((self.frame_at(start), self.frame_at(end)))
        fs = list(range(a, b + 1))
        if len(fs) > MAX_ZOOM_FRAMES:
            fs = [fs[round(i * (len(fs) - 1) / (MAX_ZOOM_FRAMES - 1))] for i in range(MAX_ZOOM_FRAMES)]
        seen = [self.boxes(f)[p][0] for f in fs for p in who if p in self.boxes(f)]
        if not seen:
            return f"error: none of {who} has a box between {start} and {end} s", []
        x0, y0 = min(s[0] for s in seen), min(s[1] for s in seen)
        x1, y1 = max(s[2] for s in seen), max(s[3] for s in seen)
        H, W = self.frames[fs[0]].shape[:2]
        mx, my = max((x1 - x0) * MARGIN, 24), max((y1 - y0) * MARGIN, 24)
        x0, y0, x1, y1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)
        scale = min(ZOOM_LONG_SIDE / max(x1 - x0, y1 - y0), 4.0)
        imgs = []
        for f in fs:
            crop = Image.fromarray(self.frames[f]).crop((int(x0), int(y0), int(x1), int(y1)))
            crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.LANCZOS)
            self.draw_boxes(crop, f, scale, (int(x0), int(y0)))
            imgs.append(self.caption(crop, f"zoom {','.join(who)}  {(f - self.f0) / FPS:.1f} s"))
        times = ", ".join(f"{(f - self.f0) / FPS:.1f}" for f in fs)
        return (f"zoom on {', '.join(who)}: {len(fs)} frames at {times} s, crop x {int(x0)}-{int(x1)}, "
                f"y {int(y0)}-{int(y1)} of the 640x360 picture, enlarged {scale:.1f}x"), imgs

    def arm_rays(self, who, t):
        p = self.people(who)[0]
        f = self.frame_at(t)
        bx = self.boxes(f)
        if p not in bx:
            return f"error: {p} has no box at {t} s", []
        kp = self.pose.get(self.v, f, bx[p][1])
        if kp is None:
            return f"error: no pose for {p} at {t} s", []
        img = Image.fromarray(self.frames[f]).convert("RGB")
        hand = {side: self.hands.get(self.v, f, bx[p][1], side) for side in ARMS} if self.hands else {}
        for hm in hand.values():
            if hm is not None:
                img = fill_mask(img, *hm, color(p))
        d = self.draw_boxes(img, f)
        H, W = self.frames[f].shape[:2]
        others = {q: b for q, (b, _) in bx.items() if q != p}
        lines = []
        for side, (sh, el, wr, tip) in ARMS.items():
            pts = {k: kp[k] for k in (sh, el, wr, tip)}
            ok = {k: v[2] >= KPT_THR for k, v in pts.items()}
            if not (ok[el] and ok[wr]) or (self.ray == "shoulder_wrist" and not ok[sh]):
                lines.append(f"{side} arm: not seen well enough")
                continue
            chain = [pts[k][:2] for k in (sh, el, wr, tip) if ok[k]]
            d.line([tuple(c) for c in chain], fill=(255, 255, 255), width=5)
            d.line([tuple(c) for c in chain], fill=color(p), width=3)
            if self.ray == "shoulder_wrist":
                start = np.array(pts[wr][:2], float)
                vec = start - np.array(pts[sh][:2], float)
            else:
                start = np.array(pts[tip][:2] if ok[tip] else pts[wr][:2], float)
                vec = start - np.array(pts[el][:2], float)
            fore = np.array(pts[wr][:2], float) - np.array(pts[el][:2], float)
            if np.linalg.norm(vec) < 3:
                lines.append(f"{side} arm: {'arm' if self.ray == 'shoulder_wrist' else 'forearm'} too short to give a direction")
                continue
            u = vec / np.linalg.norm(vec)
            hanging = self.hands is not None and np.linalg.norm(fore) >= 3 and \
                fore[1] / np.linalg.norm(fore) >= math.cos(math.radians(HANGING_DEG))
            end = start + u * ray_length(start, u, W, H)
            d.line([tuple(start), tuple(end)], fill=(255, 255, 255), width=5)
            d.line([tuple(start), tuple(end)], fill=color(p), width=2)
            d.text(tuple(start + u * 30 + np.array([4, -18])), side[0].upper(), fill=(255, 255, 255), font=FONT)
            straight = ""
            if ok[sh]:
                seg = np.linalg.norm(np.subtract(pts[sh][:2], pts[el][:2])) + np.linalg.norm(np.subtract(pts[el][:2], pts[wr][:2]))
                straight = f"straightness {np.linalg.norm(np.subtract(pts[sh][:2], pts[wr][:2])) / max(seg, 1e-6):.2f} (1 = fully straight), "
                body = max(np.linalg.norm(np.subtract(kp["left_shoulder"][:2], kp["right_shoulder"][:2])), 1.0) \
                    if kp["left_shoulder"][2] >= KPT_THR and kp["right_shoulder"][2] >= KPT_THR else None
                if body:
                    straight += f"projected arm length {seg / body:.1f} shoulder widths, "
            hits = sorted((dist, q) for q, b in others.items() if (dist := ray_box(start, u, b)) is not None)
            angles = sorted((angle_to(start, u, b), q) for q, b in others.items())
            if hanging:
                straight = "forearm hangs straight down, " + straight
            lines.append(f"{side} arm: {straight}line passes through "
                         f"{', '.join(q for _, q in hits) or 'no other person box'} (nearest first); angle to others: "
                         f"{', '.join(f'{q} {a:.0f} deg' for a, q in angles)}")
        img = self.caption(img, f"arm_rays {p}  {(f - self.f0) / FPS:.1f} s")
        return f"arm_rays {p} at {(f - self.f0) / FPS:.1f} s:\n" + "\n".join(lines), [img]

    def hand_view(self, who, start, end):
        p = self.people(who)[0]
        a, b = sorted((self.frame_at(start), self.frame_at(end)))
        fs = list(range(a, b + 1))
        if len(fs) > MAX_HAND_FRAMES:
            fs = [fs[round(i * (len(fs) - 1) / (MAX_HAND_FRAMES - 1))] for i in range(MAX_HAND_FRAMES)]
        imgs, lines = [], []
        for side in ("right", "left"):
            got = {}
            for f in fs:
                bx = self.boxes(f)
                if p in bx and (hm := self.hands.get(self.v, f, bx[p][1], side)) is not None:
                    got[f] = hm
            if not got:
                lines.append(f"{side} hand: not found")
                continue
            H, W = self.frames[fs[0]].shape[:2]
            strip = Image.new("RGB", (HAND_TILE * len(fs), HAND_TILE + 30), (0, 0, 0))
            dd = ImageDraw.Draw(strip)
            for j, f in enumerate(fs):
                near = got.get(f) or got[min(got, key=lambda g: abs(g - f))]   # no mask: keep the nearest crop
                m, (x0, y0, w, h) = near
                side_px = max(HAND_CONTEXT * max(w, h), MIN_HAND_CROP)
                cx, cy = x0 + w / 2, y0 + h / 2
                cx0, cy0 = min(max(cx - side_px / 2, 0), max(W - side_px, 0)), min(max(cy - side_px / 2, 0), max(H - side_px, 0))
                box = (int(cx0), int(cy0), int(cx0 + side_px), int(cy0 + side_px))
                tile = Image.fromarray(self.frames[f]).crop(box).resize((HAND_TILE, HAND_TILE), Image.LANCZOS)
                if f in got:
                    tile = outline_mask(tile, *got[f], box, color(p))
                strip.paste(tile, (j * HAND_TILE, 0))
                dd.text((j * HAND_TILE + 6, HAND_TILE + 5), f"{(f - self.f0) / FPS:.1f} s" + ("" if f in got else " (not found)"),
                        fill=(255, 255, 0), font=FONT)
            imgs.append(self.caption(strip, f"hand_view {p} {side} hand"))
            lines.append(f"{side} hand: found in {len(got)}/{len(fs)} frames")
        times = ", ".join(f"{(f - self.f0) / FPS:.1f}" for f in fs)
        if not imgs:
            return f"hand_view {p}: no hand found between {start} and {end} s", []
        return f"hand_view {p}, frames at {times} s (one strip per hand found):\n" + "\n".join(lines), imgs


def fill_mask(img, m, box, rgb, alpha=0.45):
    x0, y0, w, h = box
    a = np.asarray(img).copy()
    sub = a[y0:y0 + h, x0:x0 + w]
    mm = m[:sub.shape[0], :sub.shape[1]]
    sub[mm] = (sub[mm] * (1 - alpha) + np.array(rgb) * alpha).astype(np.uint8)
    return Image.fromarray(a)


def outline_mask(tile, m, box, crop, rgb):
    """draw the outline of mask m (full-frame box) on a tile made from frame crop `crop` (x0, y0, x1, y1)."""
    H, W = tile.height, tile.width
    full = np.zeros((crop[3] - crop[1], crop[2] - crop[0]), bool)
    x0, y0, w, h = box
    xs, ys = slice(max(x0 - crop[0], 0), max(min(x0 + w - crop[0], full.shape[1]), 0)), \
        slice(max(y0 - crop[1], 0), max(min(y0 + h - crop[1], full.shape[0]), 0))
    full[ys, xs] = m[ys.start - (y0 - crop[1]):ys.stop - (y0 - crop[1]), xs.start - (x0 - crop[0]):xs.stop - (x0 - crop[0])]
    big = np.asarray(Image.fromarray(full).resize((W, H), Image.NEAREST))
    edge = big & ~(np.roll(big, 2, 0) & np.roll(big, -2, 0) & np.roll(big, 2, 1) & np.roll(big, -2, 1))
    a = np.asarray(tile).copy()
    a[edge] = rgb
    return Image.fromarray(a)


def ray_length(start, u, W, H):
    ts = [t for t in ((-start[0]) / u[0] if u[0] < 0 else (W - start[0]) / u[0] if u[0] > 0 else math.inf,
                      (-start[1]) / u[1] if u[1] < 0 else (H - start[1]) / u[1] if u[1] > 0 else math.inf) if t >= 0]
    return min(ts) if ts else 0


def ray_box(start, u, b):
    """distance along the ray where it enters box b, or None (slab test)."""
    lo, hi = 0.0, math.inf
    for k in (0, 1):
        if abs(u[k]) < 1e-9:
            if not b[k] <= start[k] <= b[k + 2]:
                return None
            continue
        t0, t1 = sorted(((b[k] - start[k]) / u[k], (b[k + 2] - start[k]) / u[k]))
        lo, hi = max(lo, t0), min(hi, t1)
    return lo if lo <= hi else None


def angle_to(start, u, b):
    c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - start
    return math.degrees(math.acos(float(np.clip(c @ u / max(np.linalg.norm(c), 1e-6), -1, 1))))


if __name__ == "__main__":       # smoke: python tools.py L2_00002 -> scratch images of both tools
    item_id = sys.argv[1] if len(sys.argv) > 1 else "L2_00002"
    bench = json.load(open(os.path.join(S, "..", "data", "bench", "probe_l3_v0.json")))
    x = next(i for i in bench["items"] if i["id"] == item_id)
    env = ClipEnv(x, PoseTable(os.path.join(S, "..", "data", "bench", "probe_pose_v0.npz")))
    out = sys.argv[2] if len(sys.argv) > 2 else "."
    for g in x["gestures"]:
        for name, args in (("zoom", {"who": [g["who"]], "start": g["start"], "end": g["end"]}),
                           ("arm_rays", {"who": g["who"], "t": (g["receivers"] or [{"at": g["start"]}])[0]["at"]})):
            text, imgs = env.call(name, args)
            print(text)
            for j, im in enumerate(imgs[:3]):
                im.save(os.path.join(out, f"{item_id}_{name}_{j}.jpg"))
