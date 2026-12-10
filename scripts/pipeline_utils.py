"""Dependency-free contracts shared by extraction, tracking and CPU tests."""
import collections
import json
import math
import os
import random
import tempfile

ANN_FPS = 5.0
TRACK_SCHEMA_VERSION = 3  # v3: native sam3 pipeline, pixel-coord boxes + per-frame probs


def annotation_time(frame):
    """Annotation frame 1 is at 0.2 s (not at 0 s)."""
    return frame / ANN_FPS


def native_frame_indices(n_native_frames, native_fps, max_seconds=0):
    if n_native_frames <= 0 or native_fps <= 0 or max_seconds < 0:
        raise ValueError("Invalid video length, fps, or max_seconds")
    n = int(n_native_frames / native_fps * ANN_FPS)
    if max_seconds:
        n = min(n, int(max_seconds * ANN_FPS))
    # The final nominal timestamp may reach video duration; clamp to last frame.
    return [min(n_native_frames - 1, round(annotation_time(i + 1) * native_fps))
            for i in range(n)]


def source_id(video):
    return video.rsplit("_", 1)[0]


def source_split_counts(n, ratios=(0.7, 0.1, 0.2)):
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or not math.isclose(sum(ratios), 1.0):
        raise ValueError("Expected three positive split ratios summing to 1")
    if n < 3:
        raise ValueError(f"Need at least 3 independent sources, got {n}")
    n_tr = min(max(1, int(ratios[0] * n)), n - 2)
    n_va = min(max(1, int(ratios[1] * n)), n - n_tr - 1)
    return n_tr, n_va


def validate_split_labels(labels, split, classes):
    if len(labels) != len(split):
        raise ValueError("Labels/split length mismatch")
    counts = {}
    for i, name in enumerate(("train", "val", "test")):
        count = collections.Counter(label for label, part in zip(labels, split) if part == i)
        missing = set(classes) - set(count)
        if missing:
            raise ValueError(f"{name} split missing classes {sorted(missing)}; "
                             "use a larger source-diverse sample or a predeclared different split")
        counts[name] = dict(count)
    return counts


def smoke_indices(segments, limit, seed=0):
    """Balance debug sampling across classes and round-robin across sources.

    Return original indices, sorted to retain the decoder's per-video locality.
    This debug subset is not intended to estimate dataset performance.
    """
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if not limit or limit >= len(segments):
        return list(range(len(segments)))
    rng = random.Random(seed)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, segment in enumerate(segments):
        groups[segment["gesture"]][source_id(segment["video_id"])].append(i)
    queues = {}
    for label, sources in sorted(groups.items()):
        keys = sorted(sources)
        rng.shuffle(keys)
        for indices in sources.values():
            rng.shuffle(indices)
        ordered = []
        while keys:
            for key in keys:
                ordered.append(sources[key].pop())
            keys = [key for key in keys if sources[key]]
        queues[label] = collections.deque(ordered)
    chosen = []
    while len(chosen) < limit:
        for queue in queues.values():
            if queue and len(chosen) < limit:
                chosen.append(queue.popleft())
    return sorted(chosen)


def track_contract(tracks):
    if (tracks.get("schema_version") != TRACK_SCHEMA_VERSION
            or tracks.get("fps") != ANN_FPS
            or tracks.get("frame_zero_time_seconds") != annotation_time(1)):
        raise ValueError("Legacy/incompatible track timebase; rerun track_persons.py")
    n = tracks.get("n_frames")
    if not isinstance(n, int) or n <= 0:
        raise ValueError("Tracks must declare a positive n_frames")
    return n


def reusable_tracks(tracks, config):
    try:
        n = track_contract(tracks)
        return (tracks.get("config") == config and tracks.get("complete") is True
                and {int(k) for k in tracks["frames"]} == set(range(n)))
    except (ValueError, TypeError, KeyError):
        return False


def write_json_atomic(path, data):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", delete=False) as f:
            temporary = f.name
            json.dump(data, f, indent=1)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


INSET_CROP_FRAC = 0.6  # a track box this much inside an inset is a table-cam "person", not a player


def mask_insets(frame, rects):
    """Copy of frame with the picture-in-picture insets (data/insets.json boxes) blacked out."""
    if not rects:
        return frame
    frame = frame.copy()
    for x0, y0, x1, y1 in rects:
        frame[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = 0
    return frame


def inset_fraction(box, rects):
    """Largest fraction of box (x0,y0,x1,y1) covered by a single inset."""
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    best = 0.0
    for x0, y0, x1, y1 in rects:
        ix = max(0.0, min(box[2], x1) - max(box[0], x0))
        iy = max(0.0, min(box[3], y1) - max(box[1], y0))
        best = max(best, ix * iy / area)
    return best
