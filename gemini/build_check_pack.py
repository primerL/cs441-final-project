"""Packs for checking the test split by hand: one checker per video, about an hour of work per pack.
Check units, per person in time order: every Gemini stage-2 segment (runs of one non-social label merged into
one span) and every original social gesture. The checker marks each unit right or wrong and, when wrong, writes
what it should be (check_template.html; results are exported as JSON from the page).
Segments whose person has a box in under MIN_BOXED of their frames can be left out (Gemini tells people apart only
by the box, so its labels there may be about someone else); off for now. Social receivers come from fix_receivers.py (they may be people who are not labeled; their boxes then carry
their participant number). Spans that do not show the interaction, as decided on the review page (build_view_review.py), have no units.
Once check_packs/packs.json exists, packs keep their videos (they may already be assigned to people).
Writes check_packs/pack_NN/{check.html, videos/*.mp4} and check_packs/packs.json. Runs where the stage-2
labels, tracks and videos are (the server); expansion clips are re-encoded to H.264 (their 5 fps clips are
MPEG-4 part 2, which browsers do not play).
    python build_check_pack.py [--minutes=60]
"""
import json
from collections import Counter
import os
import re
import shutil
import subprocess
import sys

import imageio_ffmpeg

from gt_vs_video import GT_ALL, boxes_fn, short_id

S = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(S)
ROOT = os.path.dirname(EXP)
OUT = os.path.join(S, "check_packs")
DECISIONS = os.path.join(S, "check_results", "view_decisions.json")   # written by check_server.py
TAG = "v5_crop_bar_l4_both"
FPS = 5
SOCIAL = ("pointing", "showing", "giving", "reaching")
OFF_MIN_S = 1      # s; shorter dips in the participant count are tracking gaps, not another view
# videos checked by the user, not handed out: pack name -> videos (classrooms where the teacher's gestures go to
# children who are not labeled, 2026-11-09)
SPECIAL = {"pack_special": ["8LP1qbvsIY8_1500_1800", "8LP1qbvsIY8_1800_2100", "8LP1qbvsIY8_2100_2400"]}
MIN_BOXED = 0     # 0 = every segment is checked. The user postponed leaving out segments without the person's box
                  # (0.5 would drop ~350) to after the human check: drop them from the results then (2026-11-10)
MINUTES = float(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--minutes=")), 60))


def gt_toward(s):
    """Receiver of an original gesture from its representative frames; a target switch as "A → B (frame)"."""
    reps = sorted(s.get("representative_frames") or [], key=lambda r: r["frame"])
    name = lambda r: ", ".join([f"P{x}" for x in r.get("target_person_ids") or []] +
                               (["camera"] if r.get("target_person_camera") else []) +
                               (["out of frame"] if r.get("target_out_of_frame") else [])) or "?"
    if len(reps) < 2:
        return name(reps[0]) if reps else "?"
    return " → ".join(f"{name(r)} (frame {r['frame']})" for r in reps)


def units_of(v, items):
    gt = [s for s in GT_ALL if s["video_id"] == v and s["gesture"] in SOCIAL]
    out = []
    for p in sorted({x["person"] for x in items} | {f"P{s['person_id']}" for s in gt}, key=lambda p: int(p[1:])):
        merged = []
        for x in sorted([x for x in items if x["person"] == p], key=lambda x: x["start"]):
            desc = x.get("desc") or x.get("stage1_desc") or ""
            last = merged[-1] if merged else None
            if last and last["src"] == "gemini" and x["group"] != "social" and last["group"] != "social" \
                    and x["label"] == last["label"] and x["start"] <= last["end"] + 1:
                last["end"] = x["end"]
                if desc and desc not in last["desc"]:
                    last["desc"].append(desc)
                continue
            merged.append(dict(src="gemini", person=p, start=x["start"], end=x["end"], label=x["label"], group=x["group"],
                               toward=x.get("toward") if x["group"] == "social" else None, desc=[desc] if desc else []))
        merged += [dict(src="gt", person=p, start=s["start_frame"], end=s["end_frame"], label=s["gesture"], group="social",
                        toward=gt_toward(s), desc=[]) for s in gt if f"P{s['person_id']}" == p]
        merged.sort(key=lambda u: u["start"])
        out += merged
    for u in out:
        u["id"] = f"{u['src']}:{u['person']}:{u['start']}-{u['end']}"
        u["desc"] = " / ".join(u["desc"])
    return out


def off_view(v, frames):
    """Candidate frame spans of a werewolf stream that do not show the players (intro titles, studio shots with
    the players on a TV screen, the table cam full-screen, black): at least OFF_MIN_S where the 1 s running median
    of the number of participant boxes is under half the video's usual number, or their median box height under
    0.6 of the usual (75th percentiles over the video). Frames, not shots: shot cuts missed an intro -> studio
    switch. Only werewolf streams: in edited YouTube videos people leave the picture between shots for real.
    These are suggestions for the review page (build_view_review.py); the user decides what is dropped."""
    if "werewolf" not in v.lower():
        return []
    n_p = [sum(k[0] == "P" for k in b) for b in frames]
    h_p = [sorted(b[k][3] - b[k][1] for k in b if k[0] == "P") for b in frames]
    h_p = [h[len(h) // 2] if h else 0 for h in h_p]
    usual_n = sorted(n_p)[int(len(n_p) * 0.75)]
    hs = sorted(h for h in h_p if h)
    usual_h = hs[int(len(hs) * 0.75)] if hs else 0
    med = lambda x, f: sorted(x[max(0, f - 2):f + 3])[len(x[max(0, f - 2):f + 3]) // 2]
    off = [med(n_p, f) < usual_n / 2 or med(h_p, f) < 0.6 * usual_h for f in range(len(n_p))]
    out, start = [], None
    for f, o in enumerate(off + [False]):
        if o and start is None:
            start = f
        elif not o and start is not None:
            if f - start >= OFF_MIN_S * FPS:
                out.append((start, f - 1))
            start = None
    return out


def decided_drops(v):
    """Frame spans of v to drop: review candidates (build_view_review.py) decided "drop" on the review page,
    or undecided with suggestion drop."""
    f = os.path.join(OUT, "view_review", "candidates.json")
    if not os.path.exists(f):
        return []
    dec = json.load(open(DECISIONS)) if os.path.exists(DECISIONS) else {}
    return [(int(round(c["start"] * FPS)), int(round(c["end"] * FPS)) - 1) for c in json.load(open(f))
            if c["video"] == v and dec.get(c["id"], c["suggest"]) == "drop"]


def drop_spans(units, spans):
    """Units with the frames of spans removed; a unit cut in two keeps both pieces, under new ids."""
    out = []
    for u in units:
        pieces = [(u["start"], u["end"])]
        for a, b in spans:
            pieces = [q for s, e in pieces for q in ((s, min(e, a - 1)), (max(s, b + 1), e)) if q[0] <= q[1]]
        for s, e in pieces:
            out.append(dict(u, start=s, end=e, id=f"{u['src']}:{u['person']}:{s}-{e}"))
    return out


def minutes(units):
    """Rough checking time: gesture units watched at 1x plus a few seconds to decide, no-gesture spans at 2x."""
    sec = sum((u["end"] - u["start"] + 1) / FPS / 2 + 2 if u["label"] == "no-gesture" else (u["end"] - u["start"] + 1) / FPS + 4
              for u in units)
    return 3 + sec / 60


def receivers(v, items):
    """Stage-2 receivers replaced by fix_receivers.py's (rx_<video>.json: also unlabeled people), and the track names
    of the unlabeled people it named -> their participant numbers, so their boxes carry the number."""
    f = os.path.join(S, f"rx_{v}.json")
    if not os.path.exists(f):
        return {}
    rx = json.load(open(f))
    fixed = {(x["person"], x["start"], x["end"]): x for x in rx["items"] if not x.get("error")}
    for x in items:
        y = fixed.get((x["person"], x["start"], x["end"]))
        if y and x.get("group") == "social" and y.get("toward") != x.get("toward"):
            x["toward"], x["desc"] = y["toward"], y.get("desc") or x.get("desc")   # the description names the receiver
    named = {r for y in fixed.values() for r in re.findall(r"P\d+", y.get("toward") or "")}
    return {t: pn for pn, t in rx["rename"].items() if pn in named}


def video_data(v, new):
    items = json.load(open(os.path.join(S, f"lab2_{v}_{TAG}.json")))["items"]
    show = receivers(v, items)
    units = units_of(v, items)
    n = max(u["end"] for u in units)
    boxes = boxes_fn(v)
    frames = [{show.get(k, k): [round(c) for c in b] for k, b in boxes(f).items()} for f in range(0, n + 2)]   # frame f at t = f / 5 s
    spans = decided_drops(v)
    units = drop_spans(units, spans)
    boxed = lambda u: sum(u["person"] in frames[f] for f in range(u["start"], u["end"] + 1)) / (u["end"] - u["start"] + 1)
    n0 = len(units)
    units = [u for u in units if boxed(u) >= MIN_BOXED]   # Gemini knows the person only by the box (2026-11-09)
    if len(units) < n0:
        print(f"{v}: {n0 - len(units)} segments without the person's box left out")
    if spans:
        print(f"{v}: dropped {sum(b - a + 1 for a, b in spans) / FPS:.0f} s off-view {[(a / FPS, (b + 1) / FPS) for a, b in spans]}")
    return dict(id=v, file=f"videos/{short_id(v)}.mp4", source="new" if new else "original", n_frames=n, units=units,
                boxes=frames, minutes=round(minutes(units), 1))


def put_video(v, new, dst):
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if new:
        src = os.path.join(ROOT, "expansion", "video_5fps_av", f"{v}.mp4")
        part = dst.replace(".mp4", ".part.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", part], check=True)
        os.replace(part, dst)
    else:
        src = os.path.join(ROOT, "socialgesture_video", f"{v}.mp4")
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy(src, dst)


README = """English below.
1. 先把压缩包解压到一个文件夹。
2. 用 Chrome 直接双击打开里面的 check.html（不要在压缩包预览里打开，否则视频没法跳转）。
3. 在右上角填上你的名字，按页面里的「标注说明」逐段核对。进度会自动保存在这台电脑的浏览器里。
4. 全部做完后点「导出结果」，把下载的 check_pack_XX_名字.json 发回来。

1. Unzip the pack into a folder.
2. Open check.html in it by double-clicking it, in Chrome (not from a zip preview: the video could not jump).
3. Enter your name at the top right and check segment by segment as the page's Guide says (the 中文 / English
   button switches the language). Progress is saved in this computer's browser.
4. When done, click Export and send back the downloaded check_pack_XX_<name>.json.
"""


def main():
    split = json.load(open(os.path.join(EXP, "data", "split_v3_proposal.json")))
    vids = [(v, k == "new_clips") for k in ("original", "new_clips") for v, s in split[k].items() if s == "test"]
    data = {v: video_data(v, new) for v, new in vids}
    old = os.path.join(OUT, "packs.json")            # packs already handed out keep their videos
    special = {v for vs in SPECIAL.values() for v in vs}
    if os.path.exists(old) and sorted(v for p in json.load(open(old)) for v in p["videos"]) == sorted(data):
        bins = [dict(videos=[v for v in p["videos"] if v not in special], name=p["pack"])
                for p in json.load(open(old)) if p["pack"] not in SPECIAL]
        vids_left = []
    else:
        bins, vids_left = [], [(v, new) for v, new in vids if v not in special]
    bins = [b for b in bins if b["videos"]] + [dict(videos=vs, name=name) for name, vs in SPECIAL.items()]
    for b in bins:
        b["minutes"] = sum(data[v]["minutes"] for v in b["videos"])
    for v, _ in sorted(vids_left, key=lambda x: -data[x[0]]["minutes"]):   # first-fit decreasing; a video over the budget gets a pack alone
        b = next((b for b in bins if b.get("name") not in SPECIAL and b["minutes"] + data[v]["minutes"] <= MINUTES), None)
        if b is None:
            b = dict(minutes=0, videos=[])
            bins.append(b)
        b["videos"].append(v)
        b["minutes"] += data[v]["minutes"]
    template = open(os.path.join(S, "check_template.html")).read()
    index = []
    numbered = iter(f"pack_{i:02d}" for i in range(1, 1000) if f"pack_{i:02d}" not in {b.get("name") for b in bins})
    for b in bins:
        name = b.get("name") or next(numbered)
        d = os.path.join(OUT, name)
        for v in b["videos"]:
            put_video(v, dict(vids)[v], os.path.join(d, data[v]["file"]))
        open(os.path.join(d, "README.txt"), "w").write(README)
        open(os.path.join(d, "check.html"), "w").write(template.replace("__DATA__", json.dumps(
            dict(pack=name, videos=[data[v] for v in b["videos"]]), ensure_ascii=False, separators=(",", ":"))))
        index.append(dict(pack=name, minutes=round(b["minutes"]), videos=b["videos"],
                          units=sum(len(data[v]["units"]) for v in b["videos"]),
                          person_units={v: dict(Counter(u["person"] for u in data[v]["units"])) for v in b["videos"]}))
        print(name, round(b["minutes"]), "min", len(b["videos"]), "videos", index[-1]["units"], "units", flush=True)
    json.dump(index, open(os.path.join(OUT, "packs.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
