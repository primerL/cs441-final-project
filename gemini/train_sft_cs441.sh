#!/bin/bash
# Course project on boyi: fine-tune Qwen3.5-9B on train_sft_cs441.json (make_train_sft_cs441.py: the v1 set plus 1,200
# expansion training clips), same recipe as the earlier runs (sft_train.py defaults: LoRA rank 64, 2 epochs, lr 1e-4,
# 8 samples per step, at most 128 frames), then run the merged model on the course test set like eval_sft_cs441.sh.
# Waits for a running eval_sft_cs441.sh first. Start in the background:
#   setsid nohup bash train_sft_cs441.sh > ../train_sft_cs441.out 2>&1 < /dev/null &
# -> ../runs/sft_cs441/{adapter, merged, train.log}, ../bench/answers_test_cs441_v0_qwen3.5-9b-sft_cs441_nothink_frames5.json
cd "$(dirname "$0")"
export HF_HOME=$HOME/sft/hf HF_HUB_OFFLINE=1
PY=../.venv/bin/python
B=../bench
RUN=../runs/sft_cs441
NAME=qwen3.5-9b-sft_cs441
free_gpu() { for i in $(seq 90); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 8000 ] && return; sleep 10; done; }

while pgrep -u "$USER" -f "[e]val_sft_cs441.sh" > /dev/null; do sleep 30; done
pkill -u "$USER" -f "[v]llm serve"; free_gpu
echo "$(date) training start"
$PY sft_train.py $B/train_sft_cs441.json $B $RUN --merge
echo "$(date) training end"
[ -f "$RUN/merged/config.json" ] || { echo "no merged model"; exit 1; }

free_gpu
export BENCH_BASE_URL=http://localhost:8000/v1 BENCH_WORKERS=8 BENCH_TIMEOUT=3600 BENCH_NO_THINK=1
nohup setsid ../.venv/bin/vllm serve "$RUN/merged" --served-model-name "$NAME" --host 127.0.0.1 --port 8000 \
    --max-model-len 262144 --limit-mm-per-prompt '{"image": 1024}' --gpu-memory-utilization 0.9 \
    > $B/logs/vllm_cs441_$NAME.log 2>&1 < /dev/null &
for i in $(seq 120); do curl -s localhost:8000/v1/models | grep -q "\"$NAME\"" && break; sleep 10; done
echo "$(date) $NAME eval start"
$PY run_bench_l2.py "$NAME" $B/test_cs441_v0.json frames >> $B/logs/run_test_cs441_v0_$NAME.log 2>&1
echo "$(date) $NAME eval done"
pkill -u "$USER" -f "[v]llm serve"
