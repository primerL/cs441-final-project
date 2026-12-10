"""LoRA fine-tune of Qwen3.5-9B on the small three-task set from make_train_sft.py (user, 2026-11-13: one model for the
three tasks, a light fine-tune that shows some gain). The input is built exactly as run_bench_l2.py sends it at test
time (the clip's frames as JPEG q90 images, 5 fps for "frames" items and 1 fps for "frames1", then the frames lead
sentence and the question), in the chat template with thinking off; the loss is on the answer tokens only. The vision
encoder is frozen; LoRA goes on every linear layer of the language model.
A clip longer than MAX_FRAMES is evenly resampled to MAX_FRAMES frames (training memory), with the resampled lead
sentence that run_bench_l2.py uses when a prompt is too long.
Usage: python sft_train.py <train_sft_v0.json> <bench dir with the clips_* dirs> <out dir> [--epochs=2] [--merge]
         [--lr=1e-4] [--accum=8] [--max_frames=128] [--rank=64] [--model=Qwen/Qwen3.5-9B] [--limit=n (smoke test)]
  -> <out dir>/adapter (LoRA), and with --merge <out dir>/merged (full weights for vLLM) ; log in <out dir>/train.log
Several GPUs (user, 2026-11-20: full-split run on the Campus Cluster): torchrun --nproc_per_node=N sft_train.py ...
  The recipe stays the single-GPU one: each optimizer step takes the same ACCUM samples in the same order, split over
  the N ranks (ACCUM must be a multiple of N), LoRA gradients are averaged over ranks before the step. The order is cut
  to a whole number of steps. Rank 0 logs and saves.
"""
import io
import json
import math
import os
import random
import sys
import time

import imageio.v2 as iio
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

DATA, BENCH, OUT = sys.argv[1:4]
OPT = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[4:] if a.startswith("--"))
MODEL = OPT.get("model", "Qwen/Qwen3.5-9B")
EPOCHS = float(OPT.get("epochs", 2))
LR = float(OPT.get("lr", 1e-4))
ACCUM = int(OPT.get("accum", 8))
MAX_FRAMES = int(OPT.get("max_frames", 128))
RANK = int(OPT.get("rank", 64))
# the same lead sentences as run_bench_l2.py
VIDEO_LEAD = "This is a video clip of a multi-person scene, with audio."
FRAMES_LEAD = {"frames": "These are all the frames of a video clip of a multi-person scene, in order, at 5 frames per second (no audio).",
               "frames1": "These are frames of a video of a multi-person scene, in order, one frame per second (no audio)."}
STEP = {"frames": 1, "frames1": 5}
RESAMPLED_LEAD = "These are frames of a video of a multi-person scene, in order, evenly sampled at one frame every {s:.2f} seconds (no audio)."
WORLD, RANK0 = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
LOCAL = int(os.environ.get("LOCAL_RANK", 0))
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "train.log"), "a") if RANK0 == 0 else None


def log(*a):
    if RANK0:
        return
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def frames(clip, mode):
    out = []
    for k, im in enumerate(iio.get_reader(clip, format="ffmpeg")):
        if k % STEP[mode]:
            continue
        b = io.BytesIO()
        Image.fromarray(im).save(b, "JPEG", quality=90)      # the same JPEG round trip as the test requests
        out.append(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    return out


def messages(x):
    fr, lead = frames(os.path.join(BENCH, x["clips_dir"], x["clip"]), x["mode"]), FRAMES_LEAD[x["mode"]]
    q = x["question"][len(VIDEO_LEAD):] if x["question"].startswith(VIDEO_LEAD) else " " + x["question"]
    if len(fr) > MAX_FRAMES:
        sec = len(fr) * STEP[x["mode"]] / 5 / MAX_FRAMES
        fr = [fr[round(i * (len(fr) - 1) / (MAX_FRAMES - 1))] for i in range(MAX_FRAMES)]
        lead = RESAMPLED_LEAD.format(s=sec)
    return [{"role": "user", "content": [{"type": "image", "image": f} for f in fr] + [{"type": "text", "text": lead + q}]}]


def encode(proc, x):
    """prompt (chat template, generation prompt, thinking off) + answer + end of turn; labels on the answer only"""
    p = proc.apply_chat_template(messages(x), tokenize=True, return_dict=True, return_tensors="pt",
                                 add_generation_prompt=True, enable_thinking=False)
    ans = proc.tokenizer(x["answer"] + "<|im_end|>\n", add_special_tokens=False, return_tensors="pt")["input_ids"]
    n = p["input_ids"].shape[1]
    ids = torch.cat([p["input_ids"], ans], 1)
    batch = dict(p, input_ids=ids, attention_mask=torch.ones_like(ids))
    for k, v in p.items():          # other per-token fields (e.g. mm_token_type_ids): the answer is text (0)
        if k not in ("input_ids", "attention_mask") and torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == n:
            batch[k] = torch.cat([v, torch.zeros_like(ans, dtype=v.dtype)], 1)
    return batch, ans.shape[1]


def main():
    items = json.load(open(DATA))["items"]
    if "limit" in OPT:              # smoke test: a few random items
        items = random.Random(0).sample(items, int(OPT["limit"]))
    if WORLD > 1:
        assert ACCUM % WORLD == 0, (ACCUM, WORLD)
        torch.cuda.set_device(LOCAL)
        dist.init_process_group("nccl")
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": LOCAL},
                                                        attn_implementation="sdpa")
    names = sorted({n.rsplit(".", 1)[-1] for n, m in model.named_modules()
                    if isinstance(m, torch.nn.Linear) and "language_model" in n})
    target = r".*language_model.*\.(" + "|".join(names) + ")"
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, target_modules=target))
    if RANK0 == 0:
        model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    log("model", MODEL, "| LoRA r", RANK, "on", names, "| items", len(items), "| epochs", EPOCHS, "| lr", LR,
        "| accum", ACCUM, "| max frames", MAX_FRAMES, "| GPUs", WORLD)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    steps = math.ceil(len(items) * EPOCHS / ACCUM)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    order = []
    for e in range(math.ceil(EPOCHS)):
        random.Random(e).shuffle(xs := list(range(len(items))))
        order += xs
    order = order[:round(len(items) * EPOCHS)]
    if WORLD > 1:                   # whole steps only; this rank's share of every step's ACCUM samples
        order = order[:len(order) // ACCUM * ACCUM]
        steps = len(order) // ACCUM
        order = [order[g * ACCUM + j] for g in range(steps) for j in range(RANK0, ACCUM, WORLD)]
    acc = ACCUM // WORLD            # samples per rank per step
    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    t0, run, n_tok = time.time(), 0.0, 0
    loader = torch.utils.data.DataLoader([items[i] for i in order], batch_size=None, num_workers=4, prefetch_factor=2,
                                         collate_fn=lambda x: encode(proc, x))   # decode the next clips on CPU meanwhile
    for k, (batch, n_ans) in enumerate(loader):
        if k == 0:                  # check the template once: end of the prompt + the answer
            log("keys", sorted(batch), "| tokens", batch["input_ids"].shape[1], "| tail",
                repr(proc.tokenizer.decode(batch["input_ids"][0, -n_ans - 12:])))
        batch = {a: b.to("cuda") for a, b in batch.items()}
        out = model(**batch, logits_to_keep=n_ans + 1)            # logits only where the answer is predicted
        logits = out.logits[0, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits, batch["input_ids"][0, -n_ans:])
        (loss / acc).backward()
        run += loss.item()
        n_tok += batch["input_ids"].shape[1]
        if (k + 1) % acc == 0 or k + 1 == len(order):
            if WORLD > 1:           # mean over ranks = mean over the step's ACCUM samples
                for p in params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad)
                    p.grad /= WORLD
                r = torch.tensor(run, device="cuda")
                dist.all_reduce(r)
                run = r.item() / WORLD
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            s = (k + 1) // acc
            if s % 5 == 0 or k + 1 == len(order):
                log(f"step {s}/{steps} | sample {(k + 1) * WORLD}/{len(order) * WORLD} | loss {run / acc:.4f} | lr {sched.get_last_lr()[0]:.2e}"
                    f" | {time.time() - t0:.0f}s | avg tokens {n_tok // (k + 1)} | mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            run = 0.0
    if WORLD > 1:
        dist.barrier()
        if RANK0:
            dist.destroy_process_group()
            return
    model.save_pretrained(os.path.join(OUT, "adapter"))
    log("saved adapter")
    if "merge" in OPT:
        merged = model.merge_and_unload()
        merged.save_pretrained(os.path.join(OUT, "merged"))
        proc.save_pretrained(os.path.join(OUT, "merged"))
        log("saved merged")
    if WORLD > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
