"""Grade model answers on the L2 "social relation graph" test (data/bench/test_l2_v2.json; v1 has no negatives).

Answers need not follow the suggested JSON exactly (user, 2026-11-10). Each answer is first turned into a list of
{who, gesture, to, object, start, end}: directly when it already parses as that JSON, otherwise by an LLM
(gemini, text only) that only rewrites the answer into the format and must not add, drop or fix anything.
Scoring itself is rule-based, per clip:
  - match: a predicted gesture matches a reference gesture with the same who, the same gesture type and
    overlapping time (one-to-one, highest temporal IoU first). Unmatched references = misses, unmatched
    predictions = false positives.
  - to: graded only where the reference has receiver_required; correct = the SET of predicted receivers equals the
    set of reference receivers. For switching receivers (reference = [{at, to}, ...]) that means every distinct
    receiver and no extra one; order and times are not graded (user, 2026-11-10).
  - object: yes/no, graded on every match.
Reported: detection P/R/F1 (who + gesture + time), receiver accuracy and object accuracy on matches, and "full" F1
where a match also needs a correct receiver (when required) and a correct object flag. Any gesture predicted in a
negative clip (reference []) is a false positive; clip-level "any social gesture?" accuracy is reported separately
for positive and negative clips.
Items may carry "ignore" (L2 receiver queries, test_l2recv_*.json): reference-side gestures whose receiver is not
known; an unmatched prediction with the same who + gesture overlapping one of them is neither a hit nor a false
positive. Course clips (make_bench_cs441.py) also carry "ungraded_who": boxed people without labels, whose predicted
gestures are dropped the same way, and reference "object": None, which leaves the object flag ungraded.

Usage: python judge_l2.py <answers.json> [../data/bench/test_l2_v2.json]
  answers.json: {"L2_00000": "<raw model reply>", ...} (a missing id counts as the reply [])
  -> ../data/bench/judge_<answers name>.json (normalized answers are reused on a rerun when the reply is unchanged)
"""
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

S = os.path.dirname(os.path.abspath(__file__))
ANS = sys.argv[1]
_ANS = os.path.basename(ANS)                      # default bench = the one named in answers_<bench>_<model>.json
BENCH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(S, "..", "data", "bench", next(
    (f"{n}.json" for n in ("test_l2recv_v1", "test_l2_v2", "test_l2_v1") if _ANS.startswith(f"answers_{n}_")), "test_l2_v2.json"))
OUT = os.path.join(os.path.dirname(BENCH), "judge_" + os.path.basename(ANS))
GEMINI_MD = os.path.join(S, "..", "..", "gemini.md")   # Google AI Studio key (line "Gemini API Key: ...")
MODEL = "gemini-3.8-flash"
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
GESTURES = ("pointing", "showing", "giving", "reaching")

NORMALIZE = """A model was asked to list every social gesture in a video clip, each as a JSON object
{"who": "P2", "gesture": "pointing", "to": ["P4"], "object": false, "start": 1.2, "end": 3.8}.
Rewrite its answer below as a JSON list of such objects. Only copy what the answer says - do not add, drop, fix or
guess anything:
- who: the person ID as written (e.g. "P3");
- gesture: the gesture word as written;
- to: every receiver the answer names for that gesture, as written (person IDs, "camera", "out of frame"), [] if it
  names none; if it gives receivers at several moments, list all of them;
- object: true or false as the answer says, null if it does not say;
- start, end: seconds as written, null if not given.
If the answer says there is no social gesture, reply []. Reply with the JSON list only.

Answer:
"""


def llm(text, retry=4):
    key = [l.split(":", 1)[1].strip() for l in open(GEMINI_MD) if l.lower().startswith("gemini api key")][0]
    for attempt in range(retry + 1):
        try:
            r = requests.post(f"{base_url}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                              json={"model": MODEL, "temperature": 0,
                                    "messages": [{"role": "user", "content": NORMALIZE + text}]}, timeout=120)
            r.raise_for_status()
            out = strict(r.json()["choices"][0]["message"]["content"])
            if out is None:
                raise ValueError("normalizer reply is not a JSON list")
            return out
        except Exception as e:
            if attempt == retry:
                return {"error": repr(e)[:150]}
            time.sleep(5 * 2 ** attempt)


def strict(text):
    """the reply as a list of dicts if it is plain JSON (code fence allowed), else None"""
    if not isinstance(text, str):
        return text if isinstance(text, list) else None
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    t = (m.group(1) if m else text).strip()
    try:
        x = json.loads(t)
    except ValueError:
        return None
    if isinstance(x, dict):
        x = [x]
    return x if isinstance(x, list) and all(isinstance(g, dict) for g in x) else None


def person(x):
    m = re.fullmatch(r"\s*(?:p|person)?\s*_?(\d+)\s*", str(x), re.I)
    return f"P{int(m.group(1))}" if m else None


def receivers(to):
    """set of receivers from a list, a string, or a timed list [{at, to}]"""
    out = set()
    for r in to if isinstance(to, list) else [] if to in (None, "", "none") else [to]:
        if isinstance(r, dict):
            out |= receivers(r.get("to"))
            continue
        s = str(r).strip().lower()
        p = person(s)
        out.add(p if p else "camera" if "camera" in s or "viewer" in s
                else "out of frame" if "out of frame" in s or "off-screen" in s or "offscreen" in s else s)
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def clean(g):
    """one predicted gesture in the canonical form; anything that cannot be read stays None and simply won't match"""
    w = str(g.get("gesture", "")).strip().lower()
    w = next((c for c in GESTURES if w.startswith(c[:4])), w)        # point/points/pointing -> pointing
    o = g.get("object")
    o = o if isinstance(o, bool) else {"true": True, "yes": True, "false": False, "no": False}.get(str(o).lower())
    return {"who": person(g.get("who", "")), "gesture": w, "to": sorted(receivers(g.get("to"))), "object": o,
            "start": num(g.get("start")), "end": num(g.get("end"))}


def iou(a, b):
    if a["start"] is None or a["end"] is None:
        return 0.0
    s, e = sorted((a["start"], a["end"]))
    inter = min(e, b["end"]) - max(s, b["start"])
    if s == e:                                    # a single time point: counts when it lies inside the reference
        return 1e-6 if b["start"] <= s <= b["end"] else 0.0
    return max(0.0, inter) / (max(e, b["end"]) - min(s, b["start"]))


def grade(x, pred):
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) for j, r in enumerate(x["reference"])
                    if p["who"] == r["who"] and p["gesture"] == r["gesture"]), reverse=True)
    used_p, used_r, matches = set(), set(), []
    for v, i, j in pairs:
        if v > 0 and i not in used_p and j not in used_r:
            used_p.add(i), used_r.add(j)
            r, g, p = x["reference"][j], x["gestures"][j], pred[i]
            to_ok = receivers(r["to"]) == set(p["to"]) if g["receiver_required"] else None
            obj_ok = r["object"] is None or p["object"] == r["object"]      # None: the clip has no object label
            matches.append({"ref": j, "pred": i, "iou": round(v, 3), "to_ok": to_ok, "object_ok": obj_ok,
                            "full_ok": to_ok is not False and obj_ok})
    rest = [i for i in range(len(pred)) if i not in used_p]
    ign = [i for i in rest if pred[i]["who"] in x.get("ungraded_who", ())
           or any(pred[i]["who"] == g["who"] and pred[i]["gesture"] == g["gesture"] and iou(pred[i], g) > 0
                  for g in x.get("ignore", []))]
    return {"matches": matches, "missed": [j for j in range(len(x["reference"])) if j not in used_r],
            "false_pos": [i for i in rest if i not in ign], "ignored": ign}


def f1(tp, n_pred, n_ref):
    p, r = tp / max(n_pred, 1), tp / max(n_ref, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def main():
    bench = json.load(open(BENCH))["items"]
    answers = json.load(open(ANS))
    old = {x["id"]: x for x in json.load(open(OUT))["items"]} if os.path.exists(OUT) else {}
    raw = {x["id"]: answers.get(x["id"], "[]") for x in bench}

    def parse(i):
        if i in old and old[i]["raw"] == raw[i] and "error" not in old[i]["parsed"]:
            return old[i]["parsed"], old[i]["parsed_by"]
        p = strict(raw[i])
        return (p, "json") if p is not None else (llm(raw[i] if isinstance(raw[i], str) else json.dumps(raw[i])), "llm")

    with ThreadPoolExecutor(8) as ex:
        parsed = dict(zip(raw, ex.map(parse, raw)))

    rows, C = [], Counter()
    for x in bench:
        p, by = parsed[x["id"]]
        err = isinstance(p, dict)
        pred = [] if err else [clean(g) for g in p]
        r = grade(x, pred)
        rows.append({"id": x["id"], "raw": raw[x["id"]], "parsed_by": by, "parsed": p, "pred": pred, **r})
        C["missing"] += x["id"] not in answers
        C["parse_error"] += err
        C["llm"] += by == "llm"
        C["ref"] += len(x["reference"])
        n_pred = len(pred) - len(r["ignored"])           # ignored predictions count nowhere
        C["pred"] += n_pred
        C["ignored"] += len(r["ignored"])
        neg = not x["reference"]
        C["neg_clips" if neg else "pos_clips"] += 1
        C["neg_ok" if neg else "pos_ok"] += neg == (not n_pred)
        C["neg_fp"] += n_pred if neg else 0
        for m in r["matches"]:
            g = x["gestures"][m["ref"]]
            C["tp"] += 1
            C["full_tp"] += m["full_ok"]
            C["object_ok"] += m["object_ok"]
            C["iou"] += m["iou"]
            if m["to_ok"] is not None:
                k = "switching" if g["switching"] else g["receiver_status"]
                C["to_n"] += 1
                C["to_ok"] += m["to_ok"]
                C[f"to_n:{k}"] += 1
                C[f"to_ok:{k}"] += m["to_ok"]
        for j, g in enumerate(x["gestures"]):
            C[f"ref:{g['gesture']}"] += 1
            C[f"hit:{g['gesture']}"] += any(m["ref"] == j for m in r["matches"])

    tp = max(C["tp"], 1)
    summary = {
        "answers": os.path.abspath(ANS), "clips": len(bench), "reference_gestures": C["ref"], "predicted_gestures": C["pred"],
        "missing_answers": C["missing"], "parse_errors": C["parse_error"], "normalized_by_llm": C["llm"],
        "ignored_predictions": C["ignored"],
        "clip_level": {"positive_clips_with_an_answer": f"{C['pos_ok']}/{C['pos_clips']}",
                       "negative_clips_answered_empty": f"{C['neg_ok']}/{C['neg_clips']}",
                       "accuracy": round((C["pos_ok"] + C["neg_ok"]) / max(C["pos_clips"] + C["neg_clips"], 1), 4),
                       "gestures_predicted_in_negative_clips": C["neg_fp"]},
        "detection": f1(C["tp"], C["pred"], C["ref"]),
        "full": f1(C["full_tp"], C["pred"], C["ref"]),
        "receiver_accuracy_on_matches": {"all": round(C["to_ok"] / max(C["to_n"], 1), 4), "n": C["to_n"],
                                         **{k: f"{C['to_ok:' + k]}/{C['to_n:' + k]}"
                                            for k in ("person/camera", "out_of_frame", "switching")}},
        "object_accuracy_on_matches": round(C["object_ok"] / tp, 4),
        "mean_temporal_iou_on_matches": round(C["iou"] / tp, 4),
        "recall_by_gesture": {g: f"{C['hit:' + g]}/{C['ref:' + g]}" for g in GESTURES},
    }
    json.dump({"summary": summary, "items": rows}, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(OUT)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
