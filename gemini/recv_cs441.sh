#!/bin/bash
# Course project on boyi: the receiver-only questions (test_cs441_recv_v0.json, make_bench_cs441_recv.py) on the five
# Qwen models, thinking off, same vLLM flags as eval_sft_cs441.sh. Waits for a running repeat_cs441.sh first.
#   nohup setsid bash recv_cs441.sh > ../recv_cs441.out 2>&1 < /dev/null &
# -> ../bench/answers_test_cs441_recv_v0_<name>_nothink_frames5.json ; grade with judge_cs441_recv.py
cd "$(dirname "$0")"
export HF_HOME=$HOME/sft/hf HF_HUB_OFFLINE=1 BENCH_BASE_URL=http://localhost:8000/v1 BENCH_WORKERS=8 BENCH_TIMEOUT=3600 BENCH_NO_THINK=1
PY=../.venv/bin/python
B=../bench
mkdir -p $B/logs
while pgrep -u "$USER" -f "[r]epeat_cs441.sh" > /dev/null; do sleep 30; done

run() {   # model path or repo, served name
    pkill -u "$USER" -f "[v]llm serve"; sleep 20
    for i in $(seq 90); do   # wait for the previous server's GPU memory to be freed
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 8000 ] && break; sleep 10
    done
    nohup setsid ../.venv/bin/vllm serve "$1" --served-model-name "$2" --host 127.0.0.1 --port 8000 \
        --max-model-len 262144 --limit-mm-per-prompt '{"image": 1024}' --gpu-memory-utilization 0.9 \
        > $B/logs/vllm_cs441_recv_$2.log 2>&1 < /dev/null &
    for i in $(seq 120); do curl -s localhost:8000/v1/models | grep -q "\"$2\"" && break; sleep 10; done
    curl -s localhost:8000/v1/models | grep -q "\"$2\"" || { echo "$2 did not come up"; return 1; }
    echo "$(date) $2 start"
    $PY run_bench_l2.py "$2" $B/test_cs441_recv_v0.json frames >> $B/logs/run_test_cs441_recv_v0_$2.log 2>&1
    echo "$(date) $2 done"
}

run ../runs/sft_cs441/merged qwen3.5-9b-sft_cs441
run Qwen/Qwen3.5-9B qwen3.5-9b
run ../runs/sft_v1/merged qwen3.5-9b-sft_v1
run ../runs/sft_full/merged qwen3.5-9b-sft_full
run ../runs/sft_v0/merged qwen3.5-9b-sft_v0
pkill -u "$USER" -f "[v]llm serve"
echo "$(date) all done"
