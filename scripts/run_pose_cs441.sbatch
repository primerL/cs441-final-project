#!/bin/bash
#SBATCH --job-name=pose-cs441
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x-%A-%a.out
# Sapiens2 pose for the expansion clips of the course test set (data/cs441_videos.txt = "videos" of
# data/bench/test_cs441_v0.json, one per line). Tasks share the list through lock files (--claim), so the same sbatch
# can go to several partitions. Partition/account on the command line:
#   sbatch -p <partition> -A <account> scripts/run_pose_cs441.sbatch
# -> data/pose_cs441/{video}.npz (k = track frame key, as data/pose). Then clean as the original videos (CPU):
#   python scripts/clean_pose.py --videos $(cat data/cs441_videos.txt) --pose-dir data/pose_cs441 --out-dir data/pose_clean_cs441
set -euo pipefail
cd /path/to/project/social_ai/experiments
mkdir -p logs data/pose_cs441

B=/path/to/project
export PATH=$B/envs/sapiens/bin:$PATH
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME=$B/cache
export SG_VIDEO_DIR=$B/social_ai/expansion/video_5fps
export HF_HOME=$B/.hf_cache
export HF_HUB_OFFLINE=1

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/pose_persons.py --videos $(cat data/cs441_videos.txt) --claim \
    --tracks-dir data/tracks_expansion --out-dir data/pose_cs441
echo POSE_TASK_DONE
