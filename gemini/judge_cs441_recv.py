"""Grade the answers to the course project's receiver-only questions (test_cs441_recv_v0.json,
make_bench_cs441_recv.py). Rule-based, the same receiver rule as judge_l2.py: the set of receivers in the reply
must equal the labeled set (IDs written as P3 / p3 / person 3 are the same; "camera" / "viewer" = camera).
A reply that is not JSON (a code fence, or text around one {...} / [...], is allowed) counts as wrong and is listed
under parse_errors.

Usage: python judge_cs441_recv.py <answers file> [bench json]
  -> judge_<answers name>.json next to the bench ({summary, items: [{id, pred, ok}]})
"""
import json
import os
import re
import sys
from collections import Counter

S = os.path.dirname(os.path.abspath(__file__))
ANS = sys.argv[1]
BENCH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(S, "..", "data", "bench", "test_cs441_recv_v0.json")


def person(x):
    m = re.fullmatch(r"\s*(?:p|person)?\s*_?(\d+)\s*", str(x), re.I)
    return f"P{int(m.group(1))}" if m else None


def receivers(to):
    out = set()
    for r in to if isinstance(to, list) else [] if to in (None, "", "none") else [to]:
        s = str(r).strip().lower()
        p = person(s)
        out.add(p if p else "camera" if "camera" in s or "viewer" in s
                else "out of frame" if "out of frame" in s or "off-screen" in s or "offscreen" in s else s)
    return out


def parse(text):
    """the receiver set, or None if the reply cannot be read"""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    t = (m.group(1) if m else text).strip()
    for cand in [t] + re.findall(r"\{.*?\}|\[.*?\]", t, re.S)[:1]:
        try:
            x = json.loads(cand)
        except ValueError:
            continue
        if isinstance(x, list) and len(x) == 1 and isinstance(x[0], dict):
            x = x[0]
        if isinstance(x, dict) and "to" in x:
            return receivers(x["to"])
        if isinstance(x, list) and not any(isinstance(v, (dict, list)) for v in x):
            return receivers(x)
    return None


def main():
    items = json.load(open(BENCH))["items"]
    ans = json.load(open(ANS))
    C, rows = Counter(), []
    for x in items:
        raw = ans.get(x["id"])
        pred = parse(raw) if isinstance(raw, str) else None
        ok = pred is not None and pred == set(x["to"])
        C["missing"] += raw is None
        C["parse_error"] += raw is not None and pred is None
        for k in ("all", "kind:" + x["kind"], "class:" + x["gesture"]):
            C["n:" + k] += 1
            C["ok:" + k] += ok
        rows.append({"id": x["id"], "raw": raw, "pred": None if pred is None else sorted(pred), "ok": ok})
    frac = lambda k: f"{C['ok:' + k]}/{C['n:' + k]}"
    summary = {"answers": os.path.abspath(ANS), "questions": len(items), "missing_answers": C["missing"],
               "parse_errors": C["parse_error"], "accuracy": round(C["ok:all"] / len(items), 4), "right": frac("all"),
               "by_receiver": {k[5:]: frac(k) for k in sorted(k[2:] for k in C if k.startswith("n:kind:"))},
               "by_gesture": {k[6:]: frac(k) for k in sorted(k[2:] for k in C if k.startswith("n:class:"))}}
    out = os.path.join(os.path.dirname(os.path.abspath(BENCH)), "judge_" + os.path.basename(ANS))
    json.dump({"summary": summary, "items": rows}, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))
    print(out)


if __name__ == "__main__":
    main()
