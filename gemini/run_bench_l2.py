"""Ask a model the L2 / L3 questions, default sampling settings. Raw replies only - grading is judge_l2.py.
Two input modes:
  video  (default): the rendered clip as one data:video/mp4 part (video + audio; the model samples frames itself)
  frames (main setting, user 2026-11-11): every frame of the clip (5 fps = all frames, nothing dropped) as JPEG
         images in order, no audio; the question's first sentence says so, the rest is unchanged.
  frames1 (L1 whole videos, user 2026-11-11): every 5th frame (1 fps), otherwise the same; a question without the
         video lead sentence (L1) gets the frames lead put in front.
  If a model rejects a frames prompt as over its context (or over a provider's image cap: OpenRouter 30 MB /
  250 images, 2026-11-14), the frames are evenly resampled to the most that fit
  (user 2026-11-12), the lead sentence states the new spacing, and the id goes into resampled_<answers file>.
gemini-* and gemma-* models go to Google's OpenAI-compatible endpoint (key in gemini.md); any other model goes to the OpenAI-
compatible gateway in api.md (lines "url:..." and "key:..."; never printed), with the clip as a video_url part.

Usage: [BENCH_TIMEOUT=s] [BENCH_WORKERS=n] [BENCH_IDS=a,b] [BENCH_STREAM=1] [BENCH_MAX_TOKENS=n] [BENCH_NO_THINK=1] [BENCH_BASE_URL=http://localhost:8000/v1] [BENCH_API=qwen.md] python run_bench_l2.py [model] [../data/bench/test_l2_v2.json] [video|frames|frames1]
  -> ../data/bench/answers_<bench name>_<model>.json (+ "_frames5" / "_frames1" in frames / frames1 mode; the first v1 runs are answers_l2_<model>.json)  ({id: raw reply}; written as it goes, done ids are skipped on a rerun,
     failed calls are left out so a rerun retries them)
"""
import base64
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import imageio.v2 as iio
import requests
from PIL import Image

S = os.path.dirname(os.path.abspath(__file__))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.8-flash"
BENCH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(S, "..", "data", "bench", "test_l2_v2.json")
CLIPS = os.path.join(os.path.dirname(BENCH), json.load(open(BENCH)).get("clips_dir")       # L2 receiver items reuse
                     or "clips_" + os.path.basename(BENCH).replace(".json", ""))           # the L3 clips
MODE = sys.argv[3] if len(sys.argv) > 3 else "video"
API_TAG = "_" + os.environ["BENCH_API"].replace(".md", "") + "api" if os.environ.get("BENCH_API") else ""
OUT = os.path.join(os.path.dirname(BENCH), f"answers_{os.path.basename(BENCH).replace('.json', '')}_{MODEL.replace('/', '_')}{API_TAG}"
                   f"{'_nothink' if os.environ.get('BENCH_NO_THINK') == '1' else ''}"
                   f"{ {'frames': '_frames5', 'frames1': '_frames1'}.get(MODE, '')}.json")
VIDEO_LEAD = "This is a video clip of a multi-person scene, with audio."
FRAMES_LEAD = {"frames": "These are all the frames of a video clip of a multi-person scene, in order, at 5 frames per second (no audio).",
               "frames1": "These are frames of a video of a multi-person scene, in order, one frame per second (no audio)."}
STEP = {"frames": 1, "frames1": 5}            # the clips are rendered at 5 fps
RESAMPLED_LEAD = "These are frames of a video of a multi-person scene, in order, evenly sampled at one frame every {s:.2f} seconds (no audio)."
TOO_LONG = [r"prompt is too long: (?P<got>\d+) tokens.{1,15}?(?<!\d)(?P<lim>\d+) maximum",                # DeepSeek
            r"maximum context length is (?P<lim>\d+) tokens.{0,80}?(?P<got>\d+) tokens",           # OpenAI style
            r"Input length \((?P<got>\d+)\) exceeds model's maximum context length \((?P<lim>\d+)\)"]  # vLLM
IDS = set(filter(None, os.environ.get("BENCH_IDS", "").split(",")))   # run only these item ids (a trial)
GEMINI_MD = os.path.join(S, "..", "..", "gemini.md")   # Google AI Studio key (line "Gemini API Key: ...")
API_MD = os.path.join(S, "..", "..", os.environ.get("BENCH_API", "api.md"))   # BENCH_API=qwen.md / open.md: Qwen's own
                                                  # endpoint / OpenRouter (user 2026-11-14; lines "url: ..." and "api-key: ...")
if os.environ.get("BENCH_BASE_URL"):                # a local OpenAI-compatible server (vLLM on the 4090s)
    base_url, key, PART = os.environ["BENCH_BASE_URL"], "EMPTY", "video_url"
elif MODEL.startswith(("gemini", "gemma")):          # Gemma 4 too (user 2026-11-13: gemma-4-26b-a4b-it via API)
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    key = [l.split(":", 1)[1].strip() for l in open(GEMINI_MD) if l.lower().startswith("gemini api key")][0]
    PART = "image_url"                            # Google's endpoint takes video under image_url
else:
    _L = [l.strip() for l in open(API_MD) if l.strip()]
    base_url = re.sub(r"/chat/completions/?$", "", next(l.split(":", 1)[1].strip() for l in _L if l.lower().startswith("url")))
    key = re.split(r"[:=]", next(l for l in _L if l.lower().startswith(("key", "api-key", "api key"))), maxsplit=1)[1].strip()
    PART = "video_url"
TIMEOUT = int(os.environ.get("BENCH_TIMEOUT", 3600))   # s per request; hung gateway calls otherwise block a worker
WORKERS = int(os.environ.get("BENCH_WORKERS", 8))
STREAM = os.environ.get("BENCH_STREAM") == "1"   # gateway hangs on long silent non-streamed calls (qwen, 2026-11-11)
STALL = 300                                       # stream mode: s without any chunk counts as hung
MAX_TOKENS = int(os.environ.get("BENCH_MAX_TOKENS", 0))   # 0 = provider default; GLM's default 4096 is used up by
                                                  # reasoning and leaves an empty answer (user: 32k, 2026-11-12)
RESAMPLED = os.path.join(os.path.dirname(OUT), "resampled_" + os.path.basename(OUT))   # {id: frames kept}
lock = threading.Lock()


def frames(clip, window=None):
    """window: [first, last] frame (5 fps) of the clip to keep, from an item's "clip_window" (L1 split into windows,
    make_l1_windows.py). Not "window": L2/L3 items use that key for the clip's place in the source video, and reading
    it here dropped every frame (11-14 00:06-15:10 CST runs: the model got no images)."""
    out = []
    for k, im in enumerate(iio.get_reader(clip, format="ffmpeg")):
        if window and k > window[1]:
            break
        if k % STEP[MODE] or (window and k < window[0]):
            continue
        b = io.BytesIO()
        Image.fromarray(im).save(b, "JPEG", quality=90)
        out.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}})
    return out


def content_of(x, n=None):
    """n: keep only n frames, evenly spaced over the clip (input too long for the model, user 2026-11-12)."""
    clip = os.path.join(CLIPS, x["clip"])
    if MODE in FRAMES_LEAD:
        q = x["question"][len(VIDEO_LEAD):] if x["question"].startswith(VIDEO_LEAD) else " " + x["question"]
        fr, lead = frames(clip, x.get("clip_window")), x.get("lead") or FRAMES_LEAD[MODE]
        if n and n < len(fr):
            sec = len(fr) * STEP[MODE] / 5 / n
            fr = [fr[round(i * (len(fr) - 1) / (n - 1))] for i in range(n)]
            lead = RESAMPLED_LEAD.format(s=sec)
        return fr + [{"type": "text", "text": lead + q}]
    vb64 = base64.b64encode(open(clip, "rb").read()).decode()
    return [{"type": PART, PART: {"url": "data:video/mp4;base64," + vb64}}, {"type": "text", "text": x["question"]}]


NO_THINK = os.environ.get("BENCH_NO_THINK") == "1"   # vLLM: chat template with thinking off (the fine-tuned Qwen3.5
                                                  # and its zero-shot control, user 2026-11-13)


def payload(content, **kw):
    return {"model": MODEL, "messages": [{"role": "user", "content": content}], **kw,
            **({"max_tokens": MAX_TOKENS} if MAX_TOKENS else {}),
            **({"chat_template_kwargs": {"enable_thinking": False}} if NO_THINK else {})}


def post_stream(content):
    t0, out = time.time(), []
    with requests.post(f"{base_url}/chat/completions", headers={"Authorization": f"Bearer {key}"}, stream=True,
                       json=payload(content, stream=True),
                       timeout=(60, STALL)) as r:
        if r.status_code >= 400:
            r.text                                    # read the error body now; too_long() needs it after close
        r.raise_for_status()
        for line in r.iter_lines():
            if time.time() - t0 > TIMEOUT:
                raise TimeoutError(f"stream over {TIMEOUT}s")
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if "error" in d:
                raise RuntimeError(str(d["error"])[:400])
            ch = d.get("choices") or [{}]
            out.append(ch[0].get("delta", {}).get("content") or "")
            if ch[0].get("finish_reason") == "length":
                raise RuntimeError("cut off at max_tokens")   # a truncated reply is not saved
    if not "".join(out).strip():
        raise RuntimeError("empty streamed reply")   # not saved, so a rerun retries it
    return "".join(out)


def too_long(e):
    """(tokens sent, model limit) if e says the prompt is over the model's context, else None."""
    text = getattr(getattr(e, "response", None), "text", "") or ""
    for pat in TOO_LONG:
        m = re.search(pat, text)
        if m:
            return int(m["got"]), int(m["lim"])


def over_limit(e, content):
    """frames that fit if e is a provider cap on the images rather than tokens (OpenRouter, 2026-11-14): at most
    30 MB of image data per request (413), or at most 250 data-URI images (Alibaba provider); else None."""
    text = (getattr(getattr(e, "response", None), "text", "") or "") + str(e)
    imgs = [c for c in content if c["type"] == "image_url"]
    m = re.search(r"image content cannot exceed (\d+) ?MB", text)
    if m:
        mb = sum(len(c["image_url"]["url"]) for c in imgs) / 1e6   # OpenRouter counts the base64 text: decoded
        return min(int(len(imgs) * int(m[1]) / mb * 0.98), int(len(imgs) * 0.9))   # bytes needed 2-3 rounds
    m = re.search(r"max number of data-uri items\s*:\s*(\d+)", text)
    if m:
        return min(int(m[1]), len(imgs) - 1)


def ask(x, retry=4):
    content, n = content_of(x), None
    for attempt in range(retry + 1):
        try:
            if STREAM:
                return x["id"], post_stream(content), None
            r = requests.post(f"{base_url}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                              json=payload(content), timeout=TIMEOUT)
            r.raise_for_status()
            if r.json()["choices"][0].get("finish_reason") == "length":   # as in post_stream; this check was missing
                raise RuntimeError("cut off at max_tokens")   # here, so Gemma-4-12B replies cut at 16k got saved (11-15)
            msg = r.json()["choices"][0]["message"]
            reply = msg.get("content")
            if not reply:             # Keye-VL answers without <think> when it does not think; the qwen3 reasoning
                rc = msg.get("reasoning_content") or msg.get("reasoning") or ""   # parser then files it all as reasoning
                m = re.search(r"<answer>.*?</answer>", rc, re.S)
                reply = m and m.group(0)
            reply = re.sub(r"<thought>.*?</thought>", "", reply or "", flags=re.S).strip()   # Gemma 4 via Google's
                                                                                       # API thinks inline
            if not reply:
                raise RuntimeError("empty reply")    # not saved, so a rerun retries it
            return x["id"], reply, None
        except Exception as e:
            tl = too_long(e) if MODE in FRAMES_LEAD else None
            ol = over_limit(e, content) if MODE in FRAMES_LEAD and not tl else None
            if tl or ol:              # resample evenly to the most frames that fit (frame tokens scaled, 2% margin)
                n = int((n or len(content) - 1) * tl[1] / tl[0] * 0.98) if tl else ol
                content = content_of(x, n)
                with lock:
                    rs = json.load(open(RESAMPLED)) if os.path.exists(RESAMPLED) else {}
                    rs[x["id"]] = n
                    json.dump(rs, open(RESAMPLED, "w"), indent=1)
                print(x["id"], "too long", tl or "image cap", "-> resampled to", n, "frames", flush=True)
                continue
            if attempt == retry:
                return x["id"], None, repr(e)[:150]
            time.sleep(5 * 2 ** attempt)
    return x["id"], None, "still over the limit after resampling"   # last attempt was a resample


def main():
    items = json.load(open(BENCH))["items"]
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [x for x in items if not done.get(x["id"]) and (not IDS or x["id"] in IDS)]   # empty saved replies are redone
    print(MODEL, MODE, "todo", len(todo), "of", len(items), flush=True)
    errors = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        # as_completed, not ex.map: map hands results back in input order, so one item stuck in hour-long timeouts
        # held every later finished answer in memory, unsaved (Gemma-4-12B L3, 11-14 21:57 - 11-15 01:00)
        for n, f in enumerate(as_completed([ex.submit(ask, x) for x in todo]), 1):
            i, reply, err = f.result()
            if err:
                errors += 1
                print(i, "ERROR", err, flush=True)
                continue
            with lock:
                done[i] = reply
                json.dump(done, open(OUT, "w"), indent=1, ensure_ascii=False)
            if n % 25 == 0:
                print(n, "/", len(todo), flush=True)
    print(OUT, len(done), "answers,", errors, "errors")


if __name__ == "__main__":
    main()
