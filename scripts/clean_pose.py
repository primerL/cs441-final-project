"""Post-process Sapiens2 pose: drop keypoints that belong to someone/something else.

Top-down pose on overlapping person boxes leaks: a crop that contains a neighbor's
arm often "borrows" it. Three rules, applied in order (raw data/pose is untouched):

  1 INSET     keypoints inside a picture-in-picture inset (data/insets.json) are dropped;
              a crop whose box lies mostly (>= 60%) inside an inset is dropped whole
              (SAM3 tracks the hands in the table cam as extra "people").
  2 ARM       an arm whose shoulder->elbow->wrist length exceeds ARM_MAX body scales is
              impossible -> drop that side's elbow, wrist and hand.
  4 DUPLICATE the same hand (wrist + finger points coincide) on two tracks in one frame:
              keep it on the track where the arm is most plausible, drop it (and a
              coinciding elbow) from the other. Two plausible arms with different elbows
              are a real hand contact (giving/reaching) and are both kept.

Body scale = max(shoulder-hip length, 1.3 x shoulder width, 0.25 x box height).

Output: data/pose_clean/{video}.npz = raw arrays with removed scores set to 0, plus
  removed  (N,308) uint8  bitmask of the rules above (1|2|4)
and data/pose_clean/summary.json with per-video counts.

Usage (cluster, sapiens env, CPU):  python clean_pose.py --all [--workers 16]
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pipeline_utils import write_json_atomic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THR = 0.3        # keypoint "present" threshold (same as rendering)
ARM_MAX = 2.2    # max (upper arm + forearm) / body scale
ARM_OK = 1.5     # arms up to this are unquestionably plausible
DUP_FRAC = 0.3   # median hand-point distance / hand extent below which two hands are one
ELBOW_SAME = 0.3  # elbows closer than this x body scale are the same elbow
INSET, ARM, DUP = 1, 2, 4

L_SH, R_SH, L_EL, R_EL, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10


def hand_ids(names, side):
    return [i for i, n in enumerate(names)
            if n.startswith(side + "_") and ("finger" in n or "thumb" in n or n.endswith("_wrist"))]


def body_scale(kp, sc, box):
    s = [0.25 * (box[3] - box[1])]
    if sc[L_SH] > THR and sc[R_SH] > THR:
        s.append(1.3 * np.linalg.norm(kp[L_SH] - kp[R_SH]))
        if sc[L_HIP] > THR and sc[R_HIP] > THR:
            s.append(np.linalg.norm((kp[L_SH] + kp[R_SH]) / 2 - (kp[L_HIP] + kp[R_HIP]) / 2))
    return max(max(s), 1.0)


def arm_ratio(kp, sc, sh, el, wr, scale):
    """Arm length / body scale, or None if the chain isn't visible enough to judge."""
    if sc[sh] <= THR or sc[wr] <= THR:
        return None
    if sc[el] > THR:
        return (np.linalg.norm(kp[sh] - kp[el]) + np.linalg.norm(kp[el] - kp[wr])) / scale
    return np.linalg.norm(kp[sh] - kp[wr]) / scale


def clean_video(args):
    video, pose_dir, out_dir, insets = args
    z = np.load(os.path.join(pose_dir, f"{video}.npz"))
    k, bbox, kpts = z["k"], z["bbox"], z["kpts"]
    scores = z["scores"].astype(np.float32)
    names = json.loads(str(z["meta"]))["keypoint_names"]
    removed = np.zeros(scores.shape, np.uint8)
    sides = {}
    for side, sh, el in (("left", L_SH, L_EL), ("right", R_SH, R_EL)):
        h = hand_ids(names, side)
        wr = names.index(f"{side}_wrist")
        sides[side] = dict(sh=sh, el=el, wr=wr, hand=np.array(h))

    def drop(j, ids, flag):
        hit = scores[j, ids] > 0
        removed[j, np.asarray(ids)[hit]] |= flag
        scores[j, ids] = 0

    # 1 insets
    box_area = np.maximum(1.0, (bbox[:, 2] - bbox[:, 0]) * (bbox[:, 3] - bbox[:, 1]))
    for x0, y0, x1, y1 in insets:
        kp_in = (kpts[..., 0] >= x0) & (kpts[..., 0] <= x1) & (kpts[..., 1] >= y0) & (kpts[..., 1] <= y1)
        ix = np.clip(np.minimum(bbox[:, 2], x1) - np.maximum(bbox[:, 0], x0), 0, None)
        iy = np.clip(np.minimum(bbox[:, 3], y1) - np.maximum(bbox[:, 1], y0), 0, None)
        crop_in = ix * iy / box_area >= 0.6
        hit = (kp_in | crop_in[:, None]) & (scores > 0)
        removed[hit] |= INSET
        scores[hit] = 0

    # 2 impossible arms
    scale = np.array([body_scale(kpts[j], scores[j], bbox[j]) for j in range(len(k))])
    for j in range(len(k)):
        for s in sides.values():
            r = arm_ratio(kpts[j], scores[j], s["sh"], s["el"], s["wr"], scale[j])
            if r is not None and r > ARM_MAX:
                drop(j, [s["el"], *s["hand"]], ARM)

    # 4 duplicated hands across tracks in the same frame
    def cost(j, s):
        """Lower = this track is the more plausible owner of its `s` hand."""
        kp, sc = kpts[j], scores[j]
        r = arm_ratio(kp, sc, s["sh"], s["el"], s["wr"], scale[j])
        c = (1.0 if r is None else max(0.0, r - ARM_OK))
        c += 1.0 - np.mean([sc[s["sh"]], sc[s["el"]], sc[s["wr"]]])
        x, y = kp[s["wr"]]
        b = bbox[j]
        c += 0.0 if b[0] <= x <= b[2] and b[1] <= y <= b[3] else 0.5
        return c, r

    order = np.argsort(k, kind="stable")
    bounds = np.flatnonzero(np.diff(k[order])) + 1
    n_pairs = 0
    for frame in np.split(order, bounds):
        if len(frame) < 2:
            continue
        for ai, a in enumerate(frame):
            for b in frame[ai + 1:]:
                for sa in sides.values():
                    for sb in sides.values():
                        if scores[a, sa["wr"]] <= THR or scores[b, sb["wr"]] <= THR:
                            continue
                        both = (scores[a, sa["hand"]] > THR) & (scores[b, sb["hand"]] > THR)
                        pa, pb = kpts[a, sa["hand"]][both], kpts[b, sb["hand"]][both]
                        if len(pa) < 3:
                            continue
                        d = np.median(np.linalg.norm(pa - pb, axis=1))
                        ext = max(np.linalg.norm(pa.max(0) - pa.min(0)), np.linalg.norm(pb.max(0) - pb.min(0)),
                                  0.15 * min(scale[a], scale[b]))
                        if d >= DUP_FRAC * ext:
                            continue
                        (ca, ra), (cb, rb) = cost(a, sa), cost(b, sb)
                        same_elbow = (scores[a, sa["el"]] > THR and scores[b, sb["el"]] > THR and
                                      np.linalg.norm(kpts[a, sa["el"]] - kpts[b, sb["el"]])
                                      < ELBOW_SAME * min(scale[a], scale[b]))
                        if (ra is not None and rb is not None and ra <= ARM_OK and rb <= ARM_OK
                                and not same_elbow):
                            continue  # two real hands touching
                        lose, ls = (b, sb) if ca <= cb else (a, sa)
                        lose_r = rb if lose == b else ra
                        ids = list(ls["hand"])
                        if same_elbow or (lose_r is not None and lose_r > ARM_OK):
                            ids.append(ls["el"])
                        drop(lose, ids, DUP)
                        n_pairs += 1

    out = {key: z[key] for key in z.files}
    out["scores"] = scores.astype(np.float16)
    out["removed"] = removed
    tmp = os.path.join(out_dir, f"{video}.npz.tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, os.path.join(out_dir, f"{video}.npz"))
    hands = np.concatenate([sides["left"]["hand"], sides["right"]["hand"]])
    stats = {"crops": int(len(k)), "dup_hands": n_pairs}
    for flag, name in ((INSET, "inset"), (ARM, "arm"), (DUP, "dup")):
        stats[f"{name}_kpts"] = int(((removed & flag) > 0).sum())
        stats[f"{name}_crops_with_hand_removed"] = int((((removed[:, hands] & flag) > 0).any(1)).sum())
    return video, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pose-dir", default=os.path.join(ROOT, "data", "pose"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "pose_clean"))
    ap.add_argument("--insets", default=os.path.join(ROOT, "data", "insets.json"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = ap.parse_args()
    videos = args.videos
    if args.all:
        videos = sorted(f[:-4] for f in os.listdir(args.pose_dir) if f.endswith(".npz"))
    insets = json.load(open(args.insets))
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    jobs = [(v, args.pose_dir, args.out_dir, insets.get(v, [])) for v in videos]
    with ProcessPoolExecutor(args.workers) as pool:
        for video, stats in pool.map(clean_video, jobs):
            summary[video] = stats
            print(video, stats, flush=True)
    write_json_atomic(summary_path, summary)
    tot = {key: sum(s[key] for s in summary.values()) for key in next(iter(summary.values()))}
    print("TOTAL", tot, flush=True)


if __name__ == "__main__":
    main()
