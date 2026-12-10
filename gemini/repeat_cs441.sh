#!/bin/bash
# Course test set on boyi twice more per Qwen model, for the run-to-run spread (run_bench_l2.py samples at the model's
# default settings, no seed, so a rerun is a new sample). Same vLLM flags as eval_sft_cs441.sh; each model is served
# once under three names so every run gets its own answers file.
#   nohup setsid bash repeat_cs441.sh > ../repeat_cs441.out 2>&1 < /dev/null &
# -> ../bench/answers_test_cs441_v0_<name>-r2_nothink_frames5.json and ...-r3...
cd "$(dirname "$0")"
export HF_HOME=$HOME/sft/hf HF_HUB_OFFLINE=1 BENCH_BASE_URL=http://localhost:8000/v1 BENCH_WORKERS=8 BENCH_TIMEOUT=3600 BENCH_NO_THINK=1
PY=../.venv/bin/python
B=../bench
mkdir -p $B/logs

run() {   # model path or repo, served name
    pkill -u "$USER" -f "[v]llm serve"; sleep 20
    for i in $(seq 90); do   # wait for the previous server's GPU memory to be freed
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 8000 ] && break; sleep 10
    done
    nohup setsid ../.venv/bin/vllm serve "$1" --served-model-name "$2" "$2-r2" "$2-r3" --host 127.0.0.1 --port 8000 \
        --max-model-len 262144 --limit-mm-per-prompt '{"image": 1024}' --gpu-memory-utilization 0.9 \
        > $B/logs/vllm_cs441_repeat_$2.log 2>&1 < /dev/null &
    for i in $(seq 120); do curl -s localhost:8000/v1/models | grep -q "\"$2-r3\"" && break; sleep 10; done
    curl -s localhost:8000/v1/models | grep -q "\"$2-r3\"" || { echo "$2 did not come up"; return 1; }
    for R in r2 r3; do
        echo "$(date) $2-$R start"
        $PY run_bench_l2.py "$2-$R" $B/test_cs441_v0.json frames >> $B/logs/run_test_cs441_v0_$2-$R.log 2>&1
        echo "$(date) $2-$R done"
    done
}

run ../runs/sft_cs441/merged qwen3.5-9b-sft_cs441
run ../runs/sft_v1/merged qwen3.5-9b-sft_v1
run Qwen/Qwen3.5-9B qwen3.5-9b
run ../runs/sft_full/merged qwen3.5-9b-sft_full
run ../runs/sft_v0/merged qwen3.5-9b-sft_v0
pkill -u "$USER" -f "[v]llm serve"
echo "$(date) all done"
