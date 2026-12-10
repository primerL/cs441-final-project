"""Track all persons in SocialGesture videos with the NATIVE sam3 package.

One whole-video session per video (CPU offload), text concept prompt "person".
Chosen over the transformers integration after a controlled A/B on 152_1/160_1/
175_1: the transformers port drifted and merged adjacent people (74-104 giant
boxes per 20s bucket); the native pipeline produced zero on identical input.

Output schema v3, per video: data/tracks/{video}.json
  frames[k] = {track_id: [x0,y0,x1,y1] pixel coords}, where key k corresponds to
  annotation frame k+1 at t=(k+1)/5 s (native 5 fps frame index k+1; native
  frame 0 at t=0 has no annotation counterpart and is dropped).
  probs[k] = {track_id: detection probability} for the same frames.
  Track IDs are consistent across the whole video (single session).

Usage:
  python track_persons.py --videos 152_1 160_1                # explicit list
  python track_persons.py --all --shard 0 --num-shards 6      # sharded full run
  python track_persons.py --videos X --session-frames 300     # crowded video that OOMs
  python track_persons.py --video-list ids.txt --out-dir data/tracks_expansion  # SG_VIDEO_DIR=... for other dirs
"""
import argparse
import json
import os

from pipeline_utils import ANN_FPS, annotation_time, write_json_atomic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.environ.get("SG_VIDEO_DIR", "/path/to/project/social_ai/socialgesture_video")
OUT_DIR = os.path.join(ROOT, "data", "tracks")
B = "/path/to/project"
TRACK_SCHEMA_VERSION = 3
PIPELINE = "native-session-v2"  # v2: sessions capped at MAX_SESSION_FRAMES; per-video VRAM cleanup
MAX_SESSION_FRAMES = 1500  # ~5 min at 5 fps; proven safe in the full-length smoke
STITCH_IOU = 0.5


def find_checkpoint():
    import glob
    hits = glob.glob(os.path.join(os.environ.get("HF_HOME", B + "/.hf_cache"),
                                  "hub", "models--facebook--sam3", "snapshots", "*", "sam3.pt"))
    if not hits:
        raise FileNotFoundError("sam3.pt not found in HF cache")
    return hits[0]


def video_size(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if w <= 0 or h <= 0:
        raise RuntimeError(f"bad size for {path}")
    return w, h, n


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_video(predictor, path, max_frames=0, session_frames=MAX_SESSION_FRAMES, stitch=False):
    w, h, n_native = video_size(path)
    frames, probs = {}, {}
    n_expected = (n_native - 1) if not max_frames else min(max_frames, n_native - 1)

    def boxes_of(out):
        b = {}
        for j, oid in enumerate(out["out_obj_ids"]):
            x, y, bw, bh = [float(v) for v in out["out_boxes_xywh"][j]]
            b[int(oid)] = ([x * w, y * h, (x + bw) * w, (y + bh) * h], float(out["out_probs"][j]))
        return b

    # Long videos are split into session_frames sessions: tracker state grows
    # with propagation length and 14-min videos OOM both VRAM and RAM otherwise.
    # Without --stitch every session gets fresh ids and align_ids stitches identities
    # across the boundaries from annotations. With --stitch (unannotated videos) each
    # session re-runs the previous session's last frame and its ids are matched to the
    # previous ones there by box IoU (greedy, >= STITCH_IOU); unmatched ids get new numbers.
    next_id = 0
    part_start = 0
    while part_start <= n_expected:
        part_len = min(session_frames, n_expected + 1 - part_start)
        overlap = stitch and part_start > 0
        s0 = part_start - 1 if overlap else part_start
        resp = predictor.handle_request(request=dict(
            type="start_session", resource_path=path,
            offload_video_to_cpu=True, offload_state_to_cpu=True,
        ))
        sid = resp["session_id"]
        sess = {}  # native frame index -> {raw id: (box, prob)}
        try:
            first = predictor.handle_request(request=dict(
                type="add_prompt", session_id=sid, frame_index=s0, text="person",
            ))
            sess.setdefault(int(first["frame_index"]), boxes_of(first["outputs"]))
            for r in predictor.handle_stream_request(request=dict(
                type="propagate_in_video", session_id=sid,
                propagation_direction="forward", start_frame_index=s0,
                max_frame_num_to_track=part_len + (1 if overlap else 0),
            )):
                sess.setdefault(int(r["frame_index"]), boxes_of(r["outputs"]))
        finally:
            try:
                predictor.handle_request(request=dict(type="close_session", session_id=sid))
            except Exception:
                pass
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        raw_ids = sorted({oid for b in sess.values() for oid in b})
        idmap = {}
        if overlap and s0 - 1 in frames:
            prev, cur = frames[s0 - 1], sess.get(s0, {})
            pairs = sorted(((_iou(cur[r][0], prev[p]), r, p) for r in cur for p in prev), reverse=True)
            used = set()
            for v, r, p in pairs:
                if v >= STITCH_IOU and r not in idmap and p not in used:
                    idmap[r] = p
                    used.add(p)
        for r in raw_ids:
            if r not in idmap:
                idmap[r] = next_id + r
        next_id += (max(raw_ids) + 1) if raw_ids else 0
        for native_idx, b in sess.items():
            k = native_idx - 1  # annotation timebase: key k <-> native frame k+1
            if k < 0 or k in frames:
                continue
            frames[k] = {idmap[oid]: box for oid, (box, _) in b.items()}
            probs[k] = {idmap[oid]: p for oid, (_, p) in b.items()}
        part_start += part_len
    missing = set(range(n_expected)) - set(frames)
    if missing:
        raise RuntimeError(f"tracker skipped {len(missing)} frames (first: {sorted(missing)[:5]})")
    return {"schema_version": TRACK_SCHEMA_VERSION, "fps": ANN_FPS,
            "frame_zero_time_seconds": annotation_time(1),
            "n_frames": n_expected,
            "frames": {k: frames[k] for k in range(n_expected)},
            "probs": {k: probs[k] for k in range(n_expected)},
            "complete": True}


def reusable(cached, config):
    try:
        cc = cached.get("config") or {}
        # v1 (uncapped single-session) outputs that completed are equal-or-better
        # quality than v2 capped sessions; keep them.
        same_input = all(cc.get(k) == config[k] for k in
                         ("model_id", "max_frames", "video_size", "video_mtime_ns"))
        pipeline_ok = cc.get("pipeline") in ("native-single-session-v1", PIPELINE)
        return (cached.get("schema_version") == TRACK_SCHEMA_VERSION
                and same_input and pipeline_ok
                and cached.get("complete") is True
                and len(cached["frames"]) == cached["n_frames"])
    except (TypeError, KeyError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--video-list", help="file with one video name per line (names may start with '-')")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: limit annotation-rate frames")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--session-frames", type=int, default=MAX_SESSION_FRAMES,
                    help="frames per tracker session; lower for crowded videos that OOM")
    ap.add_argument("--stitch", action="store_true",
                    help="link ids across sessions by box IoU on a shared frame (videos without annotations)")
    args = ap.parse_args()
    if not 0 <= args.shard < args.num_shards:
        ap.error("--shard must be in [0, num-shards)")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.all:
        names = sorted(f[:-4] for f in os.listdir(VIDEO_DIR) if f.endswith(".mp4"))
    elif args.video_list:
        names = [ln.strip() for ln in open(args.video_list) if ln.strip()]
    else:
        names = args.videos
    if not names:
        ap.error("Select --videos, --video-list or --all")
    names = [n for i, n in enumerate(names) if i % args.num_shards == args.shard]
    print(f"shard {args.shard}/{args.num_shards}: {len(names)} videos", flush=True)

    predictor = None
    failed = []
    for name in names:
        out_path = os.path.join(args.out_dir, f"{name}.json")
        path = os.path.join(VIDEO_DIR, f"{name}.mp4")
        try:
            stat = os.stat(path)
            config = {"model_id": "facebook/sam3 (native sam3.pt)", "pipeline": PIPELINE,
                      "max_frames": args.max_frames, "session_frames": args.session_frames,
                      **({"stitch": True} if args.stitch else {}),
                      "video_size": stat.st_size, "video_mtime_ns": stat.st_mtime_ns}
            if os.path.exists(out_path) and not args.force:
                try:
                    with open(out_path) as f:
                        if reusable(json.load(f), config):
                            print("skip (complete cache)", name, flush=True)
                            continue
                except (ValueError, OSError):
                    pass
            if predictor is None:
                from sam3.model_builder import build_sam3_video_predictor
                predictor = build_sam3_video_predictor(checkpoint_path=find_checkpoint())
            result = track_video(predictor, path, args.max_frames, args.session_frames, args.stitch)
            result["config"] = config
            write_json_atomic(out_path, result)
            nt = len({t for fr in result["frames"].values() for t in fr})
            print(f"done {name}: {result['n_frames']} frames, {nt} tracks", flush=True)
        except Exception as e:
            failed.append(name)
            print("FAILED", name, repr(e), flush=True)
        finally:
            # the native predictor leaks VRAM across sessions; reclaim between videos
            if predictor is not None:
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"Tracking failed for {failed}")


if __name__ == "__main__":
    main()
