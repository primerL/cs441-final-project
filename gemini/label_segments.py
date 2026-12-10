"""Stage 2: fine-grained labels for the stage-1 segments of segment_person.py (crop).

Stage 1 (v4, 5 groups, per person, whole video): social (has a receiver) / communicative (intent, no receiver) /
non-communicative (no intent, incl. holding an object still) / occluded-gesture (hands unseen but a gesture is
evident) / no-gesture.  (v3 had 4 groups and called communicative "co-speech".)
Here every 3-5 s stage-1 segment, with the frames of that person's ORIGINAL social gestures removed, is cut
from the cropped input video (+1 s context each side, audio kept) and labeled on its own with one fine class:
  communicative     -> co-speech | expressive
  non-communicative -> manipulation | holding | self-touch
  social (stage-1 social with no original social gesture = possibly missed by the original annotation)
                    -> pointing | showing | giving | reaching
  occluded-gesture  -> any class, flagged unseen
  plus suspected-gesture (hands visible and moving, but unclear whether it is a gesture; no guessed class).
no-gesture = hands visible and certainly not moving, or unseen with no sign of a gesture.
One label per segment, chosen by group priority among the actions in it:
social > co-speech / expressive > manipulation / holding / self-touch > no-gesture
(no order inside a group, no place for suspected-gesture, no minimum duration, no secondary label: the model judges).
The model may pick any class, whatever the stage-1 group; disagreements are kept.
Stage-1 no-gesture pieces are not sent; they keep the label no-gesture (from_stage1=True).
LABEL_VERSION 1: no suspected-gesture class, small idle shifts = no-gesture, stage-1 occluded-gesture guessed as
no-gesture counted as no-gesture (not sent).  2: as above.  3: social needs evidence that the other person is the
receiver (looks / responds, the object reaches them, the hand touches them, speech addresses them); an arm merely
extended in someone's direction is not enough, and a hand going to the table / an object is manipulation.
4: only the group priority above (v1-3 also had: actions >= 0.5 s only, the longer one within a group, holding below
manipulation / self-touch, suspected-gesture just above no-gesture, a "secondary" field); leftover pieces of any
length are kept (v1-3 merged or dropped pieces < 1 s).
Output: lab2_<video>_<variant>[_l2].json, clips in lab2_clips_<video>/
--full: the stage-2 clips come from the full-frame input (only that person's box drawn) instead of the crop, so the
receivers of social gestures stay in view.
--ids (with --full): the prompt also lists every tracked person's box (0-1000 normalized) at the first, middle and
last labeled frame, as in scan_refine_video.py, so receivers are named by person ID (P1..P5) without drawing more boxes.
A variant ending in _bar (segment_person.py's default since 2026-11-02) uses the inputs whose frame number sits in a
strip under the picture.
--both: each request carries TWO frame-synchronized clips of the same frames: the crop around the person (to see the
hands and objects) and the full frame with every person's box coordinates in the prompt (to see the other people
and name receivers by ID). Implies --full --ids for the second clip.
Usage: python label_segments.py 152_1 [--variant=v4_crop] [--full [--ids] | --both]
"""
import base64
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg
import requests

from gt_vs_video import GT_ALL, boxes_fn, short_id

S = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(S, "..", ".."))   # social_ai/: videos, gemini.md (same layout locally and on the cluster)
VIDEO_ID = next((a for a in sys.argv[1:] if not a.startswith("--")), "152_1")
VARIANT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--variant=")), "v4_crop")
BOTH = "--both" in sys.argv
FULL = BOTH or "--full" in sys.argv
IDS = BOTH or (FULL and "--ids" in sys.argv)
CROPPED = "_crop" in VARIANT and not FULL
BAR = VARIANT.endswith("_bar")   # stage-1 inputs with the frame number in a strip under the picture
_v = short_id(VIDEO_ID)
SRC_DIR = os.path.join(S, f"seg_inputs_{_v}{'_crop' if CROPPED else ''}{'_bar' if BAR else ''}")
CLIP_DIR = os.path.join(S, f"lab2_clips_{_v}{'' if CROPPED else '_full'}{'_bar' if BAR else ''}")
CROP_SRC_DIR = os.path.join(S, f"seg_inputs_{_v}_crop{'_bar' if BAR else ''}")     # --both: the first clip
CROP_CLIP_DIR = os.path.join(S, f"lab2_clips_{_v}{'_bar' if BAR else ''}")
LABEL_VERSION = 4
TAG = f"{VARIANT}{'' if LABEL_VERSION == 1 else f'_l{LABEL_VERSION}'}{'_both' if BOTH else ('_full' if FULL else '') + ('_ids' if IDS else '')}"
OUT = os.path.join(S, f"lab2_{VIDEO_ID}_{TAG}.json")
MODEL = "gemini-3.8-flash"
FPS = 5
CTX = 5          # context frames on each side of a segment (1 s)
MIN_PIECE = 1    # pieces left after removing original social frames: all kept (v1-3: < 5 frames merged / dropped)
key = [l.split(":", 1)[1].strip() for l in open(os.path.join(ROOT, "gemini.md")) if l.lower().startswith("gemini api key")][0]

GROUP = {"social": "social", "communicative": "communicative", "co-speech": "communicative",   # co-speech: v3 name
         "non-communicative": "non-communicative", "occluded-gesture": "occluded-gesture",
         "suspected-gesture": "suspected", "no-gesture": "no-gesture"}    # suspected-gesture: stage-1 v5
FINE = {"pointing": "social", "showing": "social", "giving": "social", "reaching": "social",
        "co-speech": "communicative", "expressive": "communicative",
        "manipulation": "non-communicative", "holding": "non-communicative", "self-touch": "non-communicative",
        "suspected-gesture": "suspected", "no-gesture": "no-gesture"}

SCENE = {True: """This clip shows a multi-person interaction, cropped and enlarged around ONE person marked with a green
box labeled {p}. The number in the lower-left corner of every picture is its frame number (5 frames per
second). You can hear the audio. Other people may be partly or fully outside the picture.""",
         False: """This clip shows a multi-person interaction; ONE person is marked with a green box labeled {p}. The
number in the lower-left corner of every picture is its frame number (5 frames per second). You can hear
the audio."""}[CROPPED]
if BOTH:
    SCENE = """You get TWO videos of the same frames of a multi-person interaction, with audio. In both, ONE person is
marked with a green box labeled {p}, and the number in the black strip under every picture is its frame
number (5 frames per second; the same frame numbers in both videos).
- VIDEO 1 is cropped and enlarged around {p}: use it to see what {p}'s hands, and any object in them, do.
  Other people may be partly or fully outside it.
- VIDEO 2 is the full camera view: use it to see the other people, where {p}'s hands go, and who reacts."""

IDS_NOTE = """
The other people are not marked in the picture. Every tracked person's bounding box [x0,y0,x1,y1]
(0-1000 normalized, origin top-left) at three frames:
{coords}
Name receivers by these IDs."""
if BOTH:
    IDS_NOTE = IDS_NOTE.replace("not marked in the picture. Every tracked person's bounding box",
                                "not marked. Every tracked person's bounding box in VIDEO 2")

if BAR:
    SCENE = SCENE.replace("The number in the lower-left corner of every picture", "The number in the black strip under every picture") \
                 .replace("The\nnumber in the lower-left corner of every picture", "The\nnumber in the black strip under every picture")

PROMPT = SCENE + "{ids_note}" + """

Label what {p}'s HANDS do in frames {s} to {e}. The frames before {s} and after {e} are context only.
Choose exactly ONE class:

SOCIAL - a gesture done FOR other people: one or more specific other persons (one person, a group, or the
camera) are its receiver.
- pointing: index finger or hand extended toward another person (or group).
- showing: holding up or turning an object so that the other person(s) can see it (the hand need not move
  toward them; the object's visible side faces them). {p} keeps the object.
- giving: {p} holds an object and moves it toward another person so that person can take it.
- reaching: the hand moves toward another person, or toward an object that person holds or offers, to
  take or touch it.
  An open palm extended toward a listener ("your turn", "what do you think?") counts as pointing.
{evidence}COMMUNICATIVE INTENT, BUT NO RECEIVER
- co-speech: hand movements that accompany {p}'s own speech: beating the rhythm, sketching a shape, size or
  action, palms-up while explaining, counting on fingers, raising or wagging a finger while explaining,
  pointing at oneself, pointing at a place, an object or a direction that is not a person.
- expressive: an emotional reaction or a conventional gesture not tied to {p}'s own speech and not
  addressed to one person: clapping, covering the face, fist pump, shrug, throwing hands up, thumbs-up.
NO COMMUNICATIVE INTENT
- manipulation: actively handling an object only for oneself: sorting or flipping one's own cards (kept
  facing oneself), typing on or scrolling a phone, drinking, eating, playing with a toy.
- holding: holding an object without handling it (cards or a phone held still in the hand or lap).
- self-touch: touching one's own body: scratching, touching face or hair, chin on hand, rubbing hands.
  Hands only resting together or clasped (no rubbing, no scratching) are no-gesture.
UNSURE
- suspected-gesture: {p}'s hands can be seen and move, but you are not sure the movement is a gesture (a
  finger twitches, a hand shifts on the lap or lifts a little and stops).
NO GESTURE
- no-gesture: {p}'s hands can be seen and clearly do not move (resting, arms folded, nothing in them), or
  {p}'s hands cannot be seen and nothing suggests a gesture. Use it only when you are sure.

If {p}'s hands cannot be seen but there is evidence of a gesture (the shoulder or upper arm moves, the arm
extends out of the picture, others react, the speech refers to it), give your best-guess class and set
"unseen": true; otherwise "unseen": false.
If several things happen in frames {s}-{e}, choose by this order: social > co-speech / expressive >
manipulation / holding / self-touch > no-gesture. Social does not depend on whether {p} is talking.

Reply ONLY with JSON, no prose:
{{"label":"pointing|showing|giving|reaching|co-speech|expressive|manipulation|holding|self-touch|suspected-gesture|no-gesture",
"unseen":true|false,"toward":"<receiver for social classes{ids_hint}, else none>","desc":"<what {p}'s hands do>"}}"""


BOXES = boxes_fn(VIDEO_ID) if IDS else None
FH = 360 + 36 if BAR else 360    # rendered frame height (the frame strip adds 36 px under the 640x360 picture)


def coords(s, e):
    lines = []
    for f in (s, (s + e) // 2, e):
        b = {k: v for k, v in BOXES(f).items() if k.startswith("P")}
        lines.append(f"frame {f}: " + ", ".join(f"{k}=[{int(v[0] / 640 * 1000)},{int(v[1] / FH * 1000)},{int(v[2] / 640 * 1000)},"
                                               f"{int(v[3] / FH * 1000)}]" for k, v in sorted(b.items(), key=lambda x: int(x[0][1:]))))
    return "\n".join(lines)


EVIDENCE = """  A social gesture needs evidence that the other person is its receiver: that person looks at or
  responds to {p}, the object actually reaches that person's hand, the hand actually touches that person, or
  {p}'s speech addresses that person. An arm that only extends in the direction where someone happens to be
  is NOT enough. A hand that goes to the table, to an object or to {p}'s own things is manipulation (or
  holding), even if a person is in that direction.
"""


def prompt(p, s, e):
    return PROMPT.format(p=p, s=s, e=e, evidence=EVIDENCE.format(p=p) if LABEL_VERSION >= 3 else "", ids_note=IDS_NOTE.format(coords=coords(s, e)) if IDS else "",
                         ids_hint=": person ID(s) such as P3, or camera" if IDS else "")


def persons():
    """Persons with a stage-1 result for this video / variant, in ID order."""
    pre, suf = f"seg_{VIDEO_ID}_P", f"_{VARIANT}.json"
    ids = [f[len(pre):-len(suf)] for f in os.listdir(S) if f.startswith(pre) and f.endswith(suf)]
    return [f"P{i}" for i in sorted((i for i in ids if i.isdigit()), key=int)]


def gt_frames(p):
    return {f for s in GT_ALL if s["video_id"] == VIDEO_ID and f"P{s['person_id']}" == p
            for f in range(s["start_frame"], s["end_frame"] + 1)}


def pieces(p):
    """Stage-1 segments of p minus the frames of p's original social gestures; short leftovers merged."""
    d = json.load(open(os.path.join(S, f"seg_{VIDEO_ID}_{p}_{VARIANT}.json")))
    gt = gt_frames(p)
    out, removed = [], 0
    for k, s in enumerate(d["segments"]):
        run = []
        for f in range(s["start"], s["end"] + 2):
            if f <= s["end"] and f not in gt:
                run.append(f)
            elif run:
                out.append({"seg": k, "start": run[0], "end": run[-1], "stage1": s["category"],
                            "stage1_desc": s.get("desc"), "stage1_guess": s.get("guess"), "trimmed": run[0] != s["start"] or run[-1] != s["end"]})
                run = []
        removed += all(f in gt for f in range(s["start"], s["end"] + 1))
    keep = []
    for x in out:                        # a leftover < MIN_PIECE frames joins the adjacent piece, else dropped (MIN_PIECE=1: all kept)
        if x["end"] - x["start"] + 1 >= MIN_PIECE:
            keep.append(x)
        elif keep and keep[-1]["end"] == x["start"] - 1:
            keep[-1]["end"] = x["end"]
    return keep, removed, len(d["segments"])


def cut(p, s, e, src_dir=SRC_DIR, clip_dir=CLIP_DIR):
    """Frames s-CTX .. e+CTX of the rendered input video (frame k at t = k / 5 s), audio kept."""
    os.makedirs(clip_dir, exist_ok=True)
    out = os.path.join(clip_dir, f"{p}_{s}_{e}.mp4")
    if not os.path.exists(out):
        a = max(0, s - CTX) / FPS
        b = (e + CTX + 1) / FPS
        part = out.replace(".mp4", ".part.mp4")      # renamed when complete, so a killed job leaves no half clip
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{a:.2f}", "-to", f"{b:.2f}",
                        "-i", os.path.join(src_dir, f"{p}.mp4"), "-c:v", "libx264", "-crf", "23", "-c:a", "aac", part], check=True)
        os.replace(part, out)
    return out


def ask(paths, p, s, e, retry=4):
    videos = []
    for i, path in enumerate(paths):
        if len(paths) > 1:
            videos.append({"text": f"VIDEO {i + 1}:"})
        videos.append({"inlineData": {"mimeType": "video/mp4", "data": base64.b64encode(open(path, "rb").read()).decode()},
                       "videoMetadata": {"fps": FPS}})
    for attempt in range(retry + 1):
        try:
            t = time.time()
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                              params={"key": key}, timeout=300,
                              json={"contents": [{"role": "user", "parts": videos + [{"text": prompt(p, s, e)}]}],
                                    "generationConfig": {"temperature": 0.1}})
            if not r.ok:                                  # message only: the URL carries the API key
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            j = r.json()
            txt = "".join(x.get("text", "") for x in j["candidates"][0]["content"]["parts"] if not x.get("thought"))
            res = json.loads(re.sub(r",\s*([}\]])", r"\1", txt[txt.find("{"): txt.rfind("}") + 1]))
            u = j.get("usageMetadata") or {}
            res["_usage"] = {"in": u.get("promptTokenCount"), "out": u.get("candidatesTokenCount"), "sec": round(time.time() - t, 1)}
            return res
        except Exception as e_:
            if attempt == retry:
                return {"error": re.sub(r"key=[^&\s'\"]+", "key=***", repr(e_))[:200]}
            time.sleep(5 * 2 ** attempt)


def main():
    old = {(x["person"], x["start"], x["end"]): x for x in json.load(open(OUT))["items"]} if os.path.exists(OUT) else {}
    items, info = [], {}
    for p in persons():
        ps, removed, n = pieces(p)
        info[p] = {"stage1_segments": n, "removed_inside_gt_social": removed, "pieces": len(ps),
                   "trimmed": sum(x["trimmed"] for x in ps)}
        items += [dict(x, person=p, stage1_group=GROUP[x["stage1"]], suspect_missed_social=x["stage1"] == "social")
                  for x in ps]
    print(info, "items", len(items), flush=True)

    def job(x):
        if x["stage1_group"] == "no-gesture":          # not re-labeled: stage 1 already says the hands rest
            return dict(x, label="no-gesture", group="no-gesture", from_stage1=True)
        o = old.get((x["person"], x["start"], x["end"]))
        if o and not o.get("error"):
            return o
        q, s, e = x["person"], x["start"], x["end"]
        paths = ([cut(q, s, e, CROP_SRC_DIR, CROP_CLIP_DIR)] if BOTH else []) + [cut(q, s, e)]
        res = ask(paths, q, s, e)
        lab = res.get("label")
        return dict(x, label=lab, group=FINE.get(lab), unseen=res.get("unseen"), toward=res.get("toward"),
                    desc=res.get("desc"), error=res.get("error"), usage=res.get("_usage"))

    with ThreadPoolExecutor(8) as ex:
        done = list(ex.map(job, items))
    json.dump({"video": VIDEO_ID, "variant": VARIANT, "model": MODEL, "info": info, "items": done},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print("errors", sum(bool(x.get("error")) for x in done))
    print("labels", Counter(x.get("label") for x in done))
    print("stage1 group -> label", Counter((x["stage1_group"], x.get("label")) for x in done))
    print("tokens in", sum((x.get("usage") or {}).get("in") or 0 for x in done))


if __name__ == "__main__":
    main()
