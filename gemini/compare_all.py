"""Compare frames vs video mode of label_all.py on the same windows.

Per mode: coverage, class distribution, temporal stability (mean run length, class switches per
person-minute), tokens / latency; directed classes against the original annotation (frame P/R,
instances found, receivers on representative frames) and what GT gesture frames were labeled as.
Between modes: per-class confusion matrix, agreement, Cohen's kappa.
Writes compare_all.json (consumed by the visualization page).
Usage: python compare_all.py                  (windows hard-coded below, as run in the test)
"""
import json
import os
from collections import Counter

S = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(S, "..", "data")
DIRECTED = ("pointing", "showing", "giving", "reaching")
CLASSES = DIRECTED + ("co-speech", "expressive", "manipulation", "self-touch", "still", "not-visible")
WINDOWS = [("152_1", 40, 100), ("clip_1_0_300_Group_Play_Therapy-_Siblings_not_clients", 30, 90),
           ("Retrovision  ONE NIGHT ULTIMATE WEREWOLF  Retro 7_Game1", 300, 360)]
MODES = {"frames": "", "video": "_video"}
segs_all = json.load(open(os.path.join(DATA, "segments.json")))


def pct(a, b):
    return f"{a / b:.0%}" if b else "-"


def runs_of(fw, f0, f1, p):
    """Contiguous same-class runs of person p (a frame without a label breaks a run)."""
    out, cur = [], None
    for f in range(f0, f1 + 1):
        c = (fw.get(f) or {}).get(p, {}).get("class")
        if cur and c == cur[0] and f == cur[2] + 1:
            cur[2] = f
        else:
            if cur:
                out.append(cur)
            cur = [c, f, f] if c else None
    return out + ([cur] if cur else [])


def score_mode(L, G):
    f0, f1 = L["f0"], L["f1"]
    fw = {int(k): v for k, v in L["framewise"].items()}
    r = {"coverage": L["coverage"], "problems": len(L["problems"])}
    pf = [(p, f, e) for f, per in fw.items() for p, e in per.items()]
    r["dist"] = dict(Counter(e["class"] for _, _, e in pf))
    runs = [x for p in L["labels"] for x in runs_of(fw, f0, f1, p)]
    persons = {p for p, _, _ in pf}
    minutes = (f1 - f0 + 1) / 5 / 60
    r["mean_run_s"] = round(sum(b - a + 1 for _, a, b in runs) / max(1, len(runs)) / 5, 2)
    r["switches_per_person_min"] = round((len(runs) - len(persons)) / max(1, len(persons)) / minutes, 1)
    us = [c.get("_usage") or {} for c in L["chunks"].values() if not c.get("error")]
    r["tokens_in"] = sum(u.get("in") or 0 for u in us); r["tokens_out"] = sum(u.get("out") or 0 for u in us)
    r["sec_per_call"] = round(sum(u.get("sec") or 0 for u in us) / max(1, len(us)), 1)
    # ---- directed classes vs the original annotation, restricted to the window ----
    gt_pf = {(f"P{s['person_id']}", s["gesture"], f) for s in G
             for f in range(max(f0, s["start_frame"]), min(f1, s["end_frame"]) + 1)}
    pr_pf = {(p, e["class"], f) for p, f, e in pf if e["class"] in DIRECTED}
    r["tp"], r["pred"], r["gt"] = len(gt_pf & pr_pf), len(pr_pf), len(gt_pf)
    ga, pa = {(p, f) for p, _, f in gt_pf}, {(p, f) for p, _, f in pr_pf}
    r["tpa"], r["preda"] = len(ga & pa), len(pa)
    # what GT gesture frames were labeled as (only where the GT sender has a label from us)
    r["gt_as"] = {f"{g} -> {c}": n for (g, c), n in Counter(
        (g, (fw.get(f) or {}).get(p, {}).get("class", "(no label)")) for p, g, f in gt_pf).items()}
    found = n = 0
    for s in G:
        p = f"P{s['person_id']}"
        n += 1
        found += any((fw.get(f) or {}).get(p, {}).get("class") == s["gesture"]
                     for f in range(max(f0, s["start_frame"]), min(f1, s["end_frame"]) + 1))
    r["found"], r["n_inst"] = found, n
    rn = rok = 0
    for s in G:
        p = f"P{s['person_id']}"
        for rep in s.get("representative_frames") or []:
            if not f0 <= rep["frame"] <= f1:
                continue
            want = [f"P{x}" for x in rep.get("target_person_ids") or []] + (["camera"] if rep.get("target_person_camera") else [])
            e = (fw.get(rep["frame"]) or {}).get(p)
            if want and e and e["class"] in DIRECTED:
                rn += 1; rok += e.get("receiver") in want
    r["recv_ok"], r["recv_n"] = rok, rn
    return r


def agreement(La, Lb):
    a = {(p, int(f)): e["class"] for f, per in La["framewise"].items() for p, e in per.items()}
    b = {(p, int(f)): e["class"] for f, per in Lb["framewise"].items() for p, e in per.items()}
    both = a.keys() & b.keys()
    conf = Counter((a[k], b[k]) for k in both)
    n = len(both)
    po = sum(v for (x, y), v in conf.items() if x == y) / max(1, n)
    ca, cb = Counter(a[k] for k in both), Counter(b[k] for k in both)
    pe = sum(ca[c] * cb[c] for c in CLASSES) / max(1, n * n)
    # per class: of person-frames either mode calls c, share where both do (Jaccard)
    per = {c: round(conf[(c, c)] / max(1, ca[c] + cb[c] - conf[(c, c)]), 2) for c in CLASSES if ca[c] or cb[c]}
    rcv = [(La["framewise"][str(f)][p].get("receiver"), Lb["framewise"][str(f)][p].get("receiver"))
           for p, f in both if a[(p, f)] == b[(p, f)] and a[(p, f)] in DIRECTED]
    return {"n": n, "agree": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None,
            "per_class_jaccard": per, "confusion": {f"{x}|{y}": v for (x, y), v in conf.items()},
            "receiver_agree": [sum(x == y for x, y in rcv), len(rcv)]}


def main():
    out = {}
    tot = {m: Counter() for m in MODES}
    for v, t0, t1 in WINDOWS:
        L = {m: json.load(open(os.path.join(S, f"all_{v}_{t0}-{t1}{suf}.json"))) for m, suf in MODES.items()}
        f0, f1 = L["frames"]["f0"], L["frames"]["f1"]
        G = [s for s in segs_all if s["video_id"] == v and s["start_frame"] <= f1 and s["end_frame"] >= f0]
        res = {m: score_mode(L[m], G) for m in MODES}
        ag = agreement(L["frames"], L["video"])
        out[v] = {"t0": t0, "t1": t1, "modes": res, "agreement": ag}
        print(f"\n=== {v[:50]}  {t0}-{t1}s  ({len(G)} GT instances in window) ===")
        print(f"{'mode':7s} cover    found  recv   dirP  dirR  anyP  anyR  run_s sw/p/min tok_in  tok_out s/call")
        for m, r in res.items():
            print(f"{m:7s} {pct(*r['coverage']):>5s}  {r['found']:3d}/{r['n_inst']:<3d} {r['recv_ok']:2d}/{r['recv_n']:<3d} "
                  f"{pct(r['tp'], r['pred']):>5s} {pct(r['tp'], r['gt']):>5s} {pct(r['tpa'], r['preda']):>5s} {pct(r['tpa'], r['gt']):>5s} "
                  f"{r['mean_run_s']:5.1f} {r['switches_per_person_min']:6.1f}  {r['tokens_in']:7d} {r['tokens_out']:6d} {r['sec_per_call']:5.1f}")
            tot[m].update({k: r[k] for k in ("found", "n_inst", "recv_ok", "recv_n", "tp", "pred", "gt", "tpa", "preda",
                                             "tokens_in", "tokens_out")})
            tot[m].update({"cov_got": r["coverage"][0], "cov_need": r["coverage"][1]})
            tot[m].update({"d_" + k: n for k, n in r["dist"].items()})
        for m, r in res.items():
            n = sum(r["dist"].values())
            print(f"  {m:6s} classes: " + "  ".join(f"{c} {r['dist'].get(c, 0) / n:.0%}" for c in CLASSES if r["dist"].get(c)))
        for m, r in res.items():
            print(f"  {m:6s} GT frames labeled as: " + ", ".join(f"{k} {n}" for k, n in sorted(r["gt_as"].items(), key=lambda x: -x[1])))
        print(f"  between modes: agreement {ag['agree']:.0%}, kappa {ag['kappa']}, n={ag['n']}; "
              f"receiver agreement where both directed+same class {ag['receiver_agree'][0]}/{ag['receiver_agree'][1]}")
        print("  per-class Jaccard: " + "  ".join(f"{c} {j}" for c, j in ag["per_class_jaccard"].items()))
        top = sorted(((k, n) for k, n in ag["confusion"].items() if k.split("|")[0] != k.split("|")[1]), key=lambda x: -x[1])[:6]
        print("  top disagreements (frames|video): " + ", ".join(f"{k} {n}" for k, n in top))
    print("\n=== TOTAL ===")
    for m in MODES:
        r = tot[m]
        n = sum(v for k, v in r.items() if k.startswith("d_"))
        print(f"{m:7s} coverage {pct(r['cov_got'], r['cov_need'])}  found {r['found']}/{r['n_inst']}  receiver {r['recv_ok']}/{r['recv_n']}  "
              f"directed P {pct(r['tp'], r['pred'])} R {pct(r['tp'], r['gt'])}  any-directed P {pct(r['tpa'], r['preda'])} R {pct(r['tpa'], r['gt'])}  "
              f"tokens in {r['tokens_in']} out {r['tokens_out']}")
        print("        classes: " + "  ".join(f"{c} {r['d_' + c] / n:.0%}" for c in CLASSES if r.get("d_" + c)))
    json.dump(out, open(os.path.join(S, "compare_all.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
