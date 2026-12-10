#!/bin/bash
# Course test set (test_cs441_v0, make_bench_cs441.py) on boyi: the three fine-tuned Qwen3.5-9B models, then the
# zero-shot base model, thinking off. Same vLLM flags as eval_sft.sh. Layout on boyi: ~/sft/{gemini, bench, runs, hf, .venv}.
#   setsid nohup bash eval_sft_cs441.sh > ../eval_sft_cs441.log 2>&1 < /dev/null &
# -> ../bench/answers_test_cs441_v0_<name>_nothink_frames5.json ; grade with judge_l2.py <answers> <bench>
cd "$(dirname "$0")"
export HF_HOME=$HOME/sft/hf HF_HUB_OFFLINE=1 BENCH_BASE_URL=http://localhost:8000/v1 BENCH_WORKERS=8 BENCH_TIMEOUT=3600 BENCH_NO_THINK=1
PY=../.venv/bin/python
B=../bench
mkdir -p $B/logs

serve() {   # model path or repo, served name
    pkill -f "[v]llm serve"; sleep 20
    for i in $(seq 60); do   # wait for the previous server's GPU memory to be freed
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 8000 ] && break; sleep 10
    done
    nohup setsid ../.venv/bin/vllm serve "$1" --served-model-name "$2" --host 127.0.0.1 --port 8000 \
        --max-model-len 262144 --limit-mm-per-prompt '{"image": 1024}' --gpu-memory-utilization 0.9 \
        > $B/logs/vllm_cs441_$2.log 2>&1 < /dev/null &
    for i in $(seq 120); do curl -s localhost:8000/v1/models | grep -q "\"$2\"" && return 0; sleep 10; done
    echo "$2 did not come up"; return 1
}

run() {   # model path or repo, served name
    serve "$1" "$2" || return
    echo "$(date) $2 start"
    $PY run_bench_l2.py "$2" $B/test_cs441_v0.json frames >> $B/logs/run_test_cs441_v0_$2.log 2>&1
    echo "$(date) $2 done"
}

for R in sft_full sft_v1 sft_v0; do run ../runs/$R/merged qwen3.5-9b-$R; done
run Qwen/Qwen3.5-9B qwen3.5-9b
pkill -f "[v]llm serve"
