"""Sapiens2 308-keypoint pose for every SAM3-tracked person, every 5 fps frame.

Top-down: each track box in data/tracks/{video}.json is cropped (Sapiens pads the
box by 1.25x) and run through Sapiens2-pose-1b (body + feet + 2x21 hand + face
keypoints, flip-test averaged as in the official demo).

Picture-in-picture insets (data/insets.json, werewolf streams) are blacked out before
cropping, and track boxes lying >= 60% inside an inset (table-cam hands tracked as
"people") are skipped, so no keypoint comes from inset content.

Output per video: data/pose/{video}.npz
  k       (N,)        int32    track frame key; annotation frame k+1, t=(k+1)/5 s
  track   (N,)        int32    SAM3 track id (same ids as data/tracks)
  bbox    (N,4)       float32  track box x0,y0,x1,y1 (pixels)
  kpts    (N,308,2)   float32  keypoints x,y (full-frame pixels)
  scores  (N,308)     float16  heatmap confidence
  meta                str      JSON: model, config, keypoint names, timing

Usage (cluster, GPU):
  python pose_persons.py --videos 152_1 --render-dir data/pose_smoke   # smoke + QA renders
  python pose_persons.py --videos 152_1 --max-frames 150 --out-dir data/pose_speed \
      --verify data/pose_smoke/152_1.npz                                # check GPU decode
  python pose_persons.py --all --claim                                  # full run; submit as many
                                                                       # jobs as wanted, anywhere
"""
import argparse
import json
import os
import time

from pipeline_utils import ANN_FPS, INSET_CROP_FRAC, annotation_time, inset_fraction, mask_insets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.environ.get("SG_VIDEO_DIR", "/path/to/project/social_ai/socialgesture_video")
B = "/path/to/project"
POSE_DIR = os.path.join(B, "sapiens2", "sapiens", "pose")
POSE_CONFIG = os.path.join(POSE_DIR, "configs", "keypoints308", "shutterstock_goliath_3po",
                           "sapiens2_1b_keypoints308_shutterstock_goliath_3po-1024x768.py")
METAINFO = os.path.join(POSE_DIR, "configs", "_base_", "keypoints308.py")
MODEL_ID = "facebook/sapiens2-pose-1b"
KPT_THR = 0.3  # demo default; used for rendering only, raw scores are saved

BODY_NAMES = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
              "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip",
              "left_knee", "right_knee", "left_ankle", "right_ankle")


def job_tag():
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        return f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    return os.environ.get("SLURM_JOB_ID", "local")


def job_alive(tag):
    import subprocess
    try:
        r = subprocess.run(["squeue", "-h", "-j", tag, "-o", "%T"], capture_output=True, text=True, timeout=60)
    except Exception:
        return True  # can't tell -> don't steal
    if r.returncode != 0:
        return "Invalid job id" not in r.stderr
    return "RUNNING" in r.stdout or "COMPLETING" in r.stdout


def claim(out_dir, video):
    """Atomically claim a video so any number of jobs (on any partition) can share the queue.

    A lock whose owning SLURM job is gone (preempted/timed out) is stolen.
    """
    lock = os.path.join(out_dir, f"{video}.lock")
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, job_tag().encode()); os.close(fd)
            return lock
        except FileExistsError:
            try:
                owner = open(lock).read().strip()
            except FileNotFoundError:
                continue
            if not owner or job_alive(owner):  # empty = owner hasn't written its tag yet
                return None
            try:
                os.unlink(lock)
            except FileNotFoundError:
                pass
    return None


def find_checkpoint():
    import glob
    hits = glob.glob(os.path.join(os.environ.get("HF_HOME", B + "/.hf_cache"), "hub",
                                  "models--facebook--sapiens2-pose-1b", "snapshots", "*",
                                  "sapiens2_1b_pose.safetensors"))
    if not hits:
        raise FileNotFoundError("sapiens2_1b_pose.safetensors not in HF cache")
    return hits[0]


def load_model(device):
    from sapiens.pose.datasets import UDPHeatmap, parse_pose_metainfo
    from sapiens.pose.models import init_model
    model = init_model(POSE_CONFIG, find_checkpoint(), device=device)
    model.pose_metainfo = parse_pose_metainfo(dict(from_file=METAINFO))
    codec = dict(model.cfg.codec)
    assert codec.pop("type") == "UDPHeatmap"
    model.codec = UDPHeatmap(**codec)
    return model


def preprocess(model, frame_bgr, box):
    import numpy as np
    data = model.pipeline(dict(img=frame_bgr, bbox=np.asarray(box, np.float32)[None],
                               bbox_score=np.ones(1, np.float32)))
    data = model.data_preprocessor(data)
    return data["inputs"], data["data_samples"]["meta"]


def decode_udp_gpu(heat, codec):
    """Batched GPU port of UDPHeatmap.decode (argmax + DARK-UDP refinement).

    Same math as sapiens' gaussian_blur (zero-padded, rescaled to the original max)
    + refine_keypoints_dark_udp, so the 60 MB/crop heatmap never leaves the GPU.
    heat: (B,K,H,W) float32. Returns keypoints in model-input pixels (B,K,2), scores (B,K).
    """
    import torch
    import torch.nn.functional as F
    B, K, H, W = heat.shape
    vals, idx = heat.reshape(B, K, -1).max(-1)
    x = (idx % W).float(); y = torch.div(idx, W, rounding_mode="floor").float()

    ks = codec.blur_kernel_size
    sigma = 0.3 * ((ks - 1) * 0.5 - 1) + 0.8  # cv2.GaussianBlur's sigma for ksize, sigma=0
    g = torch.exp(-(torch.arange(ks, device=heat.device) - (ks - 1) / 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    hm = heat.reshape(B * K, 1, H, W)
    hm = F.conv2d(hm, g.view(1, 1, 1, ks), padding=(0, ks // 2))
    hm = F.conv2d(hm, g.view(1, 1, ks, 1), padding=(ks // 2, 0)).reshape(B, K, H, W)
    hm = hm * (vals / hm.amax((-2, -1)))[..., None, None]
    hm = hm.clamp(1e-3, 50.0).log()
    hp = F.pad(hm, (1, 1, 1, 1), mode="replicate").reshape(B, K, -1)

    base = (y.long() + 1) * (W + 2) + (x.long() + 1)
    def at(dx, dy):
        return hp.gather(-1, (base + dy * (W + 2) + dx).clamp(0, hp.shape[-1] - 1)[..., None])[..., 0]
    i_ = at(0, 0); ix1 = at(1, 0); ix1_ = at(-1, 0); iy1 = at(0, 1); iy1_ = at(0, -1)
    ix1y1 = at(1, 1); ix1_y1_ = at(-1, -1)
    dx = 0.5 * (ix1 - ix1_); dy = 0.5 * (iy1 - iy1_)
    eps = float(torch.finfo(torch.float32).eps)
    dxx = ix1 - 2 * i_ + ix1_ + eps; dyy = iy1 - 2 * i_ + iy1_ + eps
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_)
    det = dxx * dyy - dxy * dxy
    ox = (dyy * dx - dxy * dy) / det; oy = (-dxy * dx + dxx * dy) / det
    kp = torch.stack([x - ox, y - oy], -1)
    kp[vals <= 0] = -1
    hw, hh = codec.heatmap_size
    kp = kp / torch.tensor([hw - 1, hh - 1], device=heat.device) * torch.tensor(
        codec.input_size, device=heat.device, dtype=torch.float32)
    return kp, vals


def infer(model, inputs, metas, dtype):
    """inputs: B x 3 x 1024 x 768 on device. Returns full-frame kpts (B,K,2), scores (B,K)."""
    import numpy as np
    import torch
    flip = model.pose_metainfo["flip_indices"]
    with torch.no_grad():
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            pred = model(inputs)
            pred_f = model(inputs.flip(-1)).flip(-1)[:, flip]
        kp, sc = decode_udp_gpu(((pred + pred_f) / 2.0).float(), model.codec)
    kp, sc = kp.cpu().numpy(), sc.cpu().numpy()
    size = np.stack([np.asarray(m["input_size"], np.float32).reshape(2) for m in metas])
    scale = np.stack([np.asarray(m["bbox_scale"], np.float32).reshape(2) for m in metas])
    center = np.stack([np.asarray(m["bbox_center"], np.float32).reshape(2) for m in metas])
    kp = kp / size[:, None] * scale[:, None] + center[:, None] - 0.5 * scale[:, None]
    return kp.astype(np.float32), sc.astype(np.float16)


def iter_frames(path, n_frames):
    """Yield (k, bgr) for track keys k=0..n_frames-1 (native 5 fps frame k+1)."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_native = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {}
    for k in range(n_frames):
        want.setdefault(min(n_native - 1, round(annotation_time(k + 1) * fps)), []).append(k)
    i = 0
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        for k in want.pop(i, ()):
            yield k, frame
        i += 1
    cap.release()
    if want:
        raise RuntimeError(f"{path}: video ended before {len(want)} track frames")


def pose_video(model, video, tracks, batch_size, dtype, pool, max_frames=0, insets=()):
    import numpy as np
    import torch
    n = tracks["n_frames"] if not max_frames else min(max_frames, tracks["n_frames"])
    out = {"k": [], "track": [], "bbox": [], "kpts": [], "scores": []}
    pending = []  # (k, tid, box, frame)
    timing = {"preprocess": 0.0, "model+decode": 0.0}

    def flush():
        if not pending:
            return
        t = time.time()
        prepped = list(pool.map(lambda p: preprocess(model, p[3], p[2]), pending))
        timing["preprocess"] += time.time() - t; t = time.time()
        kp, sc = infer(model, torch.cat([p[0] for p in prepped]), [p[1] for p in prepped], dtype)
        timing["model+decode"] += time.time() - t
        out["k"] += [p[0] for p in pending]; out["track"] += [p[1] for p in pending]
        out["bbox"] += [p[2] for p in pending]; out["kpts"].append(kp); out["scores"].append(sc)
        pending.clear()

    for k, frame in iter_frames(os.path.join(VIDEO_DIR, f"{video}.mp4"), n):
        frame = mask_insets(frame, insets)
        for tid, box in sorted(tracks["frames"][str(k)].items(), key=lambda x: int(x[0])):
            x0, y0, x1, y1 = box
            if x1 - x0 < 4 or y1 - y0 < 4 or inset_fraction(box, insets) >= INSET_CROP_FRAC:
                continue
            pending.append((k, int(tid), box, frame))
            if len(pending) >= batch_size:
                flush()
    flush()
    print(f"  {video} timing: " + ", ".join(f"{a} {b:.0f}s" for a, b in timing.items()), flush=True)
    K = model.pose_metainfo["num_keypoints"]
    return {"k": np.asarray(out["k"], np.int32), "track": np.asarray(out["track"], np.int32),
            "bbox": np.asarray(out["bbox"], np.float32).reshape(-1, 4),
            "kpts": np.concatenate(out["kpts"]) if out["kpts"] else np.zeros((0, K, 2), np.float32),
            "scores": np.concatenate(out["scores"]) if out["scores"] else np.zeros((0, K), np.float16)}


def draw_sets(meta):
    """Body + hand keypoint ids and the skeleton links among them (face dropped for legibility)."""
    name2id = meta["keypoint_name2id"]
    ids = {name2id[n] for n in BODY_NAMES if n in name2id}
    ids |= {i for n, i in name2id.items() if "finger" in n or "thumb" in n}
    links = [(a, b, c) for (a, b), c in zip(meta["skeleton_links"], meta["skeleton_link_colors"])
             if a in ids and b in ids]
    return sorted(ids), links


def draw_pose(img, kpts, scores, ids, links, meta, scale, thick):
    import cv2
    for a, b, c in links:
        if scores[a] > KPT_THR and scores[b] > KPT_THR:
            pa = tuple(int(v * scale) for v in kpts[a]); pb = tuple(int(v * scale) for v in kpts[b])
            cv2.line(img, pa, pb, tuple(int(v) for v in c[::-1]), thick, cv2.LINE_AA)
    for i in ids:
        if scores[i] > KPT_THR:
            c = meta["keypoint_colors"][i]
            cv2.circle(img, tuple(int(v * scale) for v in kpts[i]), max(1, thick),
                       tuple(int(v) for v in c[::-1]), -1, cv2.LINE_AA)


def render(video, res, meta, out_dir, segments, scale=2):
    """QA: full-video mp4 with skeletons + a PNG (full frame and gesturer zoom) per gesture segment."""
    import cv2
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    ids, links = draw_sets(meta)
    by_k = {}
    for j, k in enumerate(res["k"]):
        by_k.setdefault(int(k), []).append(j)
    n = int(res["k"].max()) + 1 if len(res["k"]) else 0
    rep = {s["rep_frame"] - 1: s for s in segments if s.get("rep_frame")}
    writer = None
    for k, frame in iter_frames(os.path.join(VIDEO_DIR, f"{video}.mp4"), n):
        img = cv2.resize(frame, None, fx=scale, fy=scale)
        for j in by_k.get(k, ()):
            draw_pose(img, res["kpts"][j], res["scores"][j].astype(np.float32), ids, links, meta, scale, 2)
            x0, y0 = res["bbox"][j][:2]
            cv2.putText(img, f"T{res['track'][j]}", (int(x0 * scale) + 4, int(y0 * scale) + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"{video} f{k + 1} t={annotation_time(k + 1):.1f}s", (10, img.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(out_dir, f"{video}_pose.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), ANN_FPS, img.shape[1::-1])
        writer.write(img)
        if k in rep:
            s = rep[k]
            cv2.imwrite(os.path.join(out_dir, f"{video}_f{k + 1}_{s['gesture']}_P{s['person_id']}.png"), img)
    if writer is not None:
        writer.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--claim", action="store_true",
                    help="with --all: take videos via lock files instead of fixed shards")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--tracks-dir", default=os.path.join(ROOT, "data", "tracks"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "pose"))
    ap.add_argument("--insets", default=os.path.join(ROOT, "data", "insets.json"),
                    help="detect_insets.py output; these regions are blacked out")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fp32", action="store_true", help="disable bf16 autocast")
    ap.add_argument("--max-frames", type=int, default=0, help="debug: first N 5 fps frames only")
    ap.add_argument("--render-dir", default=None, help="write QA mp4 + per-gesture PNGs here")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)),
                    help="threads for crop preprocessing")
    ap.add_argument("--verify", default=None,
                    help="compare against a reference npz (e.g. the CPU-decode smoke output)")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch

    videos = args.videos
    if args.all:
        videos = sorted(f[:-5] for f in os.listdir(args.tracks_dir) if f.endswith(".json"))
        if not args.claim:
            videos = videos[args.shard::args.num_shards]
    os.makedirs(args.out_dir, exist_ok=True)
    insets = json.load(open(args.insets))

    device = "cuda"
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    t0 = time.time()
    model = load_model(device)
    meta = model.pose_metainfo
    print(f"loaded {MODEL_ID} in {time.time() - t0:.0f}s; {len(videos)} videos", flush=True)
    segments = json.load(open(os.path.join(ROOT, "data", "segments.json"))) if args.render_dir else []

    for vi, video in enumerate(videos):
        out_path = os.path.join(args.out_dir, f"{video}.npz")
        if os.path.exists(out_path) and not args.max_frames and not args.render_dir:
            print(f"[{vi + 1}/{len(videos)}] skip {video} (done)", flush=True)
            continue
        lock = claim(args.out_dir, video) if args.claim else None
        if args.claim and lock is None:
            continue
        if args.claim and os.path.exists(out_path):  # finished between listing and claiming
            os.unlink(lock)
            continue
        tracks = json.load(open(os.path.join(args.tracks_dir, f"{video}.json")))
        if not tracks.get("complete"):
            print(f"[{vi + 1}/{len(videos)}] skip {video} (tracks incomplete)", flush=True)
            if lock:
                os.unlink(lock)
            continue
        t = time.time()
        with ThreadPoolExecutor(args.workers) as pool:
            res = pose_video(model, video, tracks, args.batch_size, dtype, pool, args.max_frames,
                             insets.get(video, []))
        dt = time.time() - t
        info = {"model": MODEL_ID, "config": os.path.basename(POSE_CONFIG), "flip_test": True,
                "dtype": str(dtype), "fps": ANN_FPS, "frame_zero_time_seconds": annotation_time(1),
                "keypoint_names": [meta["keypoint_id2name"][i] for i in range(meta["num_keypoints"])],
                "n_crops": int(len(res["k"])), "seconds": round(dt, 1),
                "masked_insets": insets.get(video, [])}
        tmp = f"{out_path}.{job_tag()}.tmp.npz"
        np.savez_compressed(tmp, meta=json.dumps(info), **res)
        os.replace(tmp, out_path)
        if lock:
            os.unlink(lock)
        print(f"[{vi + 1}/{len(videos)}] {video}: {len(res['k'])} crops in {dt:.0f}s "
              f"({len(res['k']) / max(dt, 1e-6):.1f} crops/s)", flush=True)

        if args.render_dir:
            render(video, res, meta, args.render_dir,
                   [s for s in segments if s["video_id"] == video])
            print(f"rendered QA to {args.render_dir}", flush=True)

        if args.verify:
            ref = np.load(args.verify)
            key = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(ref["k"], ref["track"]))}
            pairs = [(j, key[(int(a), int(b))]) for j, (a, b) in enumerate(zip(res["k"], res["track"]))
                     if (int(a), int(b)) in key]
            a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
            conf = (res["scores"][a] > KPT_THR) & (ref["scores"][b] > KPT_THR)
            d = np.linalg.norm(res["kpts"][a] - ref["kpts"][b], axis=-1)[conf]
            ds = np.abs(res["scores"][a].astype(np.float32) - ref["scores"][b].astype(np.float32))
            print(f"verify vs {args.verify}: {len(pairs)} crops, confident kpts "
                  f"median {np.median(d):.3f}px p99 {np.percentile(d, 99):.3f}px max {d.max():.2f}px; "
                  f"score |diff| max {ds.max():.4f}", flush=True)


if __name__ == "__main__":
    main()
