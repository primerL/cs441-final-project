"""Course project (CS 441): figures for the report, made locally from the blind-pack clips (the 100 test clips kept
on the laptop) and the result files.
  example_right.png / example_wrong.png   four frames of a test clip over its first labeled gesture, where
                                          Gemini 3.8 Flash's triplets are all right / its recipient is wrong
  examples.json                           the labels and the model's answer of those two clips (for the caption)
  triplet_f1.png                          triplet F1 per model with the 95% interval (Qwen: mean of 3 runs)
Usage (needs numpy, cv2, PIL, matplotlib): python make_figures_cs441.py  -> ../cs441_submission/figures/
"""
import json
import os

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(S, "..", "data", "bench")
R = os.path.join(B, "cs441_results")
OUT = os.path.join(S, "..", "cs441_submission", "figures")
os.makedirs(OUT, exist_ok=True)
items = json.load(open(os.path.join(B, "test_cs441_blind_v0.json")))["items"]
J = {r["id"]: r for r in json.load(open(os.path.join(R, "judge_answers_test_cs441_v0_gemini-3.8-flash_frames5.json")))["items"]}


def frames(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, im = cap.read()
        if not ok:
            return out
        out.append(im[:, :, ::-1])


def pick(kind):
    out = []
    for x in items:
        r = J[x["source_id"]]
        n = len(x["subjects"]) + len(x["ungraded_who"])
        if x["negative"] or x["duration"] > 8 or not 2 <= n <= 4 or len(x["reference"]) > 2 or r["false_pos"] or r["missed"] or r["ignored"]:
            continue
        oks = [m["to_ok"] for m in r["matches"]]
        if len(oks) == len(x["reference"]) and None not in oks and (
                (kind == "right" and all(oks)) or (kind == "wrong" and len(oks) == 1 and not oks[0] and x["reference"][0]["to"] and r["pred"][r["matches"][0]["pred"]]["to"])):
            out.append(x)
    return out


res = {}
for kind in ("right", "wrong"):
    cands = pick(kind)
    print(kind, len(cands), [x["id"] for x in cands][:10])
    x = cands[0]
    r = J[x["source_id"]]
    fr = frames(os.path.join(B, "cs441_blind_pack", "clips", x["clip"]))
    g = x["reference"][0]
    ks = [min(max(int(round(t * 5)), 0), len(fr) - 1) for t in np.linspace(g["start"], g["end"], 4)]
    Image.fromarray(np.concatenate([fr[k] for k in ks], 1)).save(os.path.join(OUT, f"example_{kind}.png"))
    res[kind] = {"blind_id": x["id"], "test_id": x["source_id"], "frames_at_s": [k / 5 for k in ks],
                 "labels": [{k: g[k] for k in ("who", "gesture", "to", "start", "end")} for g in x["reference"]],
                 "gemini_3.8_flash": [{k: p[k] for k in ("who", "gesture", "to", "start", "end")} for p in r["pred"]]}
json.dump(res, open(os.path.join(OUT, "examples.json"), "w"), indent=1)
print(json.dumps(res, indent=1))

St = json.load(open(os.path.join(R, "cs441_stats.json")))
order = [("gemini-3.8-flash", "Gemini 3.8 Flash\nzero-shot"), ("gemini-4-hydrogen-eap", "Gemini-4-Hydrogen\nzero-shot"),
         ("qwen3.5-9b-sft_cs441", "Qwen fine-tuned\n3.6k orig. + 1.2k ours"), ("qwen3.5-9b-sft_full", "Qwen fine-tuned\n21.8k orig."),
         ("qwen3.5-9b", "Qwen3.5-9B\nzero-shot"), ("qwen3.5-9b-sft_v1", "Qwen fine-tuned\n3.6k orig."), ("qwen3.5-9b-sft_v0", "Qwen fine-tuned\n1.2k orig.")]
val, lo, hi = [], [], []
for m, _ in order:
    r = St["repeats"].get(m)
    v, ci = (r["mean"], r["ci"]) if r else (St["models"][m]["triplet_f1"], St["models"][m]["triplet_f1_ci"])
    val.append(100 * v), lo.append(100 * (v - ci[0])), hi.append(100 * (ci[1] - v))
fig, ax = plt.subplots(figsize=(9.5, 3.6), dpi=200)
cols = ["#8a8f98", "#8a8f98", "#1f5fbf", "#7fa6dc", "#8a8f98", "#7fa6dc", "#7fa6dc"]
ax.bar(range(len(order)), val, yerr=[lo, hi], color=cols, capsize=4, width=0.62)
for k, v in enumerate(val):
    ax.text(k + 0.34, v + 0.3, f"{v:.1f}", ha="left", va="bottom", fontsize=9)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([n for _, n in order], fontsize=8)
ax.set_ylabel("Triplet F1 (%)")
ax.set_ylim(0, 40)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Triplet F1 on our test set (95% interval over videos; Qwen models: mean of 3 runs)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "triplet_f1.png"))
print("chart saved")
