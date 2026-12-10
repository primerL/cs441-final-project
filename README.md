# Recognizing Who Gestures to Whom in Multi-Person Video

Code for our CS 441 (Fall 2026) final project. Given a short multi-person video clip, a model lists every social
gesture as a triplet: who makes it, which gesture (pointing / showing / giving / reaching), and to whom, with
start and end time. We compare zero-shot video-language models, a fine-tuned Qwen3.5-9B, and a recipient
classifier on pose cues, on a test set built from videos we collected and labeled.

The videos, labels and model weights are not in this repository (unpublished research data); see
[DATA_CARD.md](DATA_CARD.md) for a description of the data.

## What is where

| Report section | File | What it does |
|---|---|---|
| Data | `scripts/track_persons.py` | tracks every person (SAM 3): boxes and stable IDs |
| Data | `gemini/label_segments.py`, `gemini/build_check_pack.py` | first-pass labels per person; review packs for the annotators |
| Data | `gemini/make_bench_cs441.py` | builds the test set from the reviewed labels: clips around gestures, gesture-free clips, scoring rules (`BENCH_SIDE=train` builds the fine-tuning clips) |
| Data | `gemini/render_bench_clips.py` | renders the clips the models see: boxes, IDs, time strip |
| Data | `gemini/make_blind_pack_cs441.py`, `gemini/blind_pack_cs441.html`, `gemini/agree_cs441.py` | blind re-annotation pack (local web page) and its agreement statistics |
| ML Approach, baseline | `gemini/run_bench_l2.py` | asks a model the question on every clip (Gemini API or a local vLLM server) |
| ML Approach, A | `gemini/make_train_sft.py`, `gemini/make_train_sft_cs441.py`, `gemini/sft_train.py` | fine-tuning sets and LoRA fine-tuning of Qwen3.5-9B |
| ML Approach, A | `gemini/train_sft_cs441.sh`, `gemini/eval_sft_cs441.sh`, `gemini/repeat_cs441.sh`, `gemini/recv_cs441.sh` | training and evaluation runs on the GPU machine |
| ML Approach, B | `scripts/pose_persons.py`, `scripts/clean_pose.py`, `scripts/run_pose_cs441.sbatch` | 2D pose (Sapiens) for every tracked person |
| ML Approach, B | `agent/recv_classifier.py`, `agent/diag/recv_cues.py`, `agent/tools.py` | pose cues, the recipient classifier (features, fit, feature-group selection), and re-ranking of a model's answer |
| Experiments | `gemini/judge_l2.py` | rule-based grading: matches predictions to labels, triplet / detection precision, recall, F1 |
| Experiments | `gemini/stats_cs441.py` | result tables, video-level paired bootstrap, repeat runs, McNemar tests |
| Experiments | `gemini/errors_cs441.py` | error breakdown: what happened to every labeled gesture and every prediction |
| Experiments | `gemini/make_bench_cs441_recv.py`, `gemini/judge_cs441_recv.py` | recipient-only questions (true sender, class and time given) and their grading |
| Report | `gemini/make_figures_cs441.py` | figures of the report from the result files |

The other files in `gemini/` are helpers these scripts import.

## Order of the pipeline

1. Track people in the videos, label them (first pass + annotator review).
2. `make_bench_cs441.py` then `make_bench_cs441.py --render`: test clips and references.
3. `run_bench_l2.py <model> test_cs441_v0.json frames`, then `judge_l2.py <answers> test_cs441_v0.json` for every model.
4. Fine-tuning: `make_train_sft_cs441.py`, `sft_train.py <train json> <clips dir> <run dir> --merge`, then step 3 on the merged model.
5. Recipient classifier: pose for the test videos, then `recv_classifier.py feats train`, `feats cs441`, `fit`, and `rerank <judge file>`.
6. `stats_cs441.py` and `errors_cs441.py` for the tables.

Each script's docstring gives its exact usage. Paths in the batch scripts are those of our machines.

## Requirements

Python 3.10+, numpy, Pillow, imageio (with ffmpeg), requests; PyTorch, transformers, peft and vLLM for fine-tuning
and local inference; SAM 3 and Sapiens for tracking and pose. A Gemini API key is read from a local file that is
not part of the repository.
