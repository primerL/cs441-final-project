"""Render the windows (any length) of a benchmark item file: the full 640x360 frame with every annotated person's box and ID
(P<annotation id>; unannotated tracks T<n> are not drawn, as in label_segments.py --ids), the time inside the window
in a 36 px strip under the picture (never on it, see segment_person.py), and the original audio.
Usage: python render_bench_clips.py [../data/bench/test_l23_v0.json]  -> ../data/bench/clips_<name>/<clip>
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import imageio.v2 as iio2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gt_vs_video import boxes_fn

S = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(S, "..", ".."))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(S, "..", "data", "bench", "test_l23_v0.json")
OUT = os.path.join(os.path.dirname(SRC), "clips_" + os.path.basename(SRC).replace(".json", ""))
FONTS = "/System/Library/Fonts" if os.path.isdir("/System/Library/Fonts") else os.path.join(ROOT, "fonts")
FPS, BAR_H = 5, 36
COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40)]


def video_path(v):
    return next(p for p in (os.path.join(ROOT, "socialgesture_video", f"{v}.mp4"),
                            os.path.join(ROOT, "expansion", "video_5fps_av", f"{v}.mp4")) if os.path.exists(p))


def render_video(v, windows):
    """windows: list of (first frame, last frame, clip name); frames are annotation frames = reader indices at 5 fps"""
    font = ImageFont.truetype(os.path.join(FONTS, "Helvetica.ttc"), 18)
    font_bar = ImageFont.truetype(os.path.join(FONTS, "Helvetica.ttc"), 22)
    boxes, src = boxes_fn(v), video_path(v)
    reader = iio2.get_reader(src, format="ffmpeg")
    done = 0
    for w0, w1, name in windows:
        out = os.path.join(OUT, name)
        if os.path.exists(out):
            continue
        silent = out.replace(".mp4", "_silent.mp4")
        wr = iio2.get_writer(silent, fps=FPS, codec="libx264", quality=None, macro_block_size=1,
                             ffmpeg_params=["-crf", "23"])
        last = None
        for f in range(w0, w1 + 1):
            try:
                img = Image.fromarray(reader.get_data(f)).convert("RGB")
                last = img
            except IndexError:
                img = last.copy()
            d = ImageDraw.Draw(img)
            for p, b in sorted(boxes(f).items()):
                if not p.startswith("P"):
                    continue
                c = COLORS[(int(p[1:]) - 1) % len(COLORS)]
                d.rectangle(b, outline=c, width=3)
                tw = d.textlength(p, font=font)
                x, y = max(0, b[0]), max(0, b[1])
                d.rectangle([x, y, x + tw + 8, y + 22], fill=c)
                d.text((x + 4, y + 1), p, fill=(0, 0, 0) if sum(c) > 380 else (255, 255, 255), font=font)
            canvas = Image.new("RGB", (img.size[0], img.size[1] + BAR_H), (0, 0, 0))
            canvas.paste(img, (0, 0))
            ImageDraw.Draw(canvas).text((8, img.size[1] + 6), f"{(f - w0) / FPS:.1f} s", fill=(255, 255, 0), font=font_bar)
            wr.append_data(np.asarray(canvas))
        wr.close()
        part = out.replace(".mp4", ".part.mp4")      # renamed when complete
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent,
                        "-ss", f"{w0 / FPS:.2f}", "-t", f"{(w1 - w0 + 1) / FPS:.2f}", "-i", src,
                        "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", part], check=True)
        os.replace(part, out)
        os.remove(silent)
        done += 1
    return v, done


if __name__ == "__main__":
    items = json.load(open(SRC))["items"]
    os.makedirs(OUT, exist_ok=True)
    jobs = {}
    for x in items:
        jobs.setdefault(x["video"], {})[tuple(x["window"])] = x["clip"]
    with ProcessPoolExecutor(8) as ex:
        for v, n in ex.map(render_video, jobs, [sorted((a, b, c) for (a, b), c in w.items()) for w in jobs.values()]):
            print(v, n, flush=True)
    print(OUT, len(os.listdir(OUT)))
