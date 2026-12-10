"""Fine-tuning set with expansion clips (CS 441 course project, 2026-12-08): the v1 set (train_sft_v1.json, 1,200
items per task from the original training videos) plus N_EXP scene-level items from the expansion TRAIN clips
(train_cs441_v0.json = BENCH_SIDE=train make_bench_cs441.py), half with gestures and half without, drawn at random.
The fine-tuned models saw only original videos (96% pointing); the course test set is expansion clips, where reaching,
showing and giving are common. No expansion train clip shares a source with a test clip.
Labels of the new items = Gemini stage-2 labels, not human-checked. Answer = the scene-level format of
make_train_sft.py. These clips have no object yes/no label: "object" is the majority value of the gesture's class in
the original training labels (true for giving / reaching / showing, false for pointing).
Usage (server): python make_train_sft_cs441.py
  -> ../data/bench/train_sft_cs441_exp.json (the new items alone), ../data/bench/train_sft_cs441.json (v1 + new);
     clips of the new items are in clips_train_cs441_v0/ (BENCH_SIDE=train python make_bench_cs441.py --render)
"""
import json
import os
import random

S = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(S, "..", "data", "bench")
N_EXP = int(os.environ.get("SFT_N", 1200))
OBJECT = {"giving": True, "reaching": True, "showing": True, "pointing": False}
random.seed(0)

items = json.load(open(os.path.join(B, "train_cs441_v0.json")))["items"]
pos, neg = [x for x in items if not x["negative"]], [x for x in items if x["negative"]]
pick = sorted(random.sample(pos, N_EXP // 2) + random.sample(neg, N_EXP - N_EXP // 2), key=lambda x: x["id"])
new = [dict(id="E" + x["id"], task="L3", clips_dir="clips_train_cs441_v0", clip=x["clip"], mode="frames", question=x["question"],
            answer=json.dumps([dict(who=g["who"], gesture=g["gesture"], to=[r for r in g["to"] if r != "no-ID"],
                                    object=OBJECT[g["gesture"]], start=g["start"], end=g["end"]) for g in x["gestures"]],
                              ensure_ascii=False)) for x in pick]
v1 = json.load(open(os.path.join(B, "train_sft_v1.json")))
json.dump(dict(note=__doc__.split("\n")[0], items=new), open(os.path.join(B, "train_sft_cs441_exp.json"), "w"), indent=1,
          ensure_ascii=False)
json.dump(dict(note=__doc__.split("\n")[0], items=v1["items"] + new), open(os.path.join(B, "train_sft_cs441.json"), "w"),
          indent=1, ensure_ascii=False)
G = [g for x in new for g in json.loads(x["answer"])]
print("v1 items", len(v1["items"]), "+ expansion items", len(new), "(", sum(x["answer"] == "[]" for x in new), "empty ) from",
      len({x["video"] for x in pick}), "clips' sources")
print("expansion gestures", len(G), {c: sum(g["gesture"] == c for g in G) for c in OBJECT})
