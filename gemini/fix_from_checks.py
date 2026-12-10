"""Corrected labels from the human check (check_server.py): every unit a checker marked wrong is rewritten from the
class they picked (fix) and their note. A note that only names a class -> that class; otherwise Gemini (text only,
no video) turns the original label + the checker's class and note into the corrected annotation (a note that only
describes the action gets the class whose check-page definition fits it), split where the note gives a time
([12.3s] = video time, inserted by the page). Units marked right are kept as they are. check_fixes_manual.json
overrides a unit by hand where the model misread its note.
Descriptions (user, 2026-11-11): kept through the check. A unit marked right keeps Gemini's description; every
corrected piece gets Gemini's description rewritten (text only) to agree with the correction and the note, one
English sentence in the same style (desc; the note-based text the first pass wrote stays as desc_from_note).
Answers are cached by request, so reruns only ask for new or edited verdicts while the check goes on.
Writes check_fixes.json {"units": [{pack, video, id, src, person, start, end, checker, ok, orig: {label, toward,
desc}, fix, note, pieces: [{start, end, label, group, toward, desc, desc_from_note}], unclear, how}], "summary"}.
    python fix_from_checks.py [--jobs=8]
"""
import glob
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

S = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(S))
RESULTS = os.path.join(S, "check_results")
OUT = os.path.join(S, "check_fixes.json")
CACHE = os.path.join(S, "check_fixes_cache.json")
DCACHE = os.path.join(S, "check_fixes_desc_cache.json")  # corrected descriptions (desc_prompt), by request
MANUAL_F = os.path.join(S, "check_fixes_manual.json")   # "<video>|<unit id>": {"pieces": [{label, toward, desc, start?, end?}], "why"}
MANUAL = json.load(open(MANUAL_F)) if os.path.exists(MANUAL_F) else {}
MODEL = "gemini-3.8-flash"
FPS = 5
GROUP = {"pointing": "social", "showing": "social", "giving": "social", "reaching": "social",
         "co-speech": "communicative", "expressive": "communicative",
         "manipulation": "non-communicative", "holding": "non-communicative", "self-touch": "non-communicative",
         "suspected-gesture": "suspected", "occluded-gesture": "occluded-gesture", "no-gesture": "no-gesture"}
STR = r'"(?:[^"\\]|\\.)*"'
DEFS = {k: json.loads(d) for k, d in re.findall(r'"?([\w-]+)"?: \[' + rf"(?:{STR},\s*){{4}}({STR})\]",
                                                       open(os.path.join(S, "check_template.html")).read())}   # check-page definitions
key = [l.split(":", 1)[1].strip() for l in open(os.path.join(ROOT, "gemini.md")) if l.lower().startswith("gemini api key")][0]


def pack_data(pack):
    """The data embedded in the pack page: {"pack", "videos": [{id, units, boxes (per frame {name: box}), ...}]}."""
    h = open(os.path.join(S, "check_packs", pack, "check.html")).read()
    i = h.find("const DATA = ") + len("const DATA = ")
    return json.JSONDecoder().raw_decode(h[i:])[0]


def pack_units(pack):
    """unit id -> unit, per video."""
    return {v["id"]: {u["id"]: u for u in v["units"]} for v in pack_data(pack)["videos"]}


def prompt(u, fix, note):
    s, e = u["start"] / FPS, (u["end"] + 1) / FPS
    return f"""A human checker reviewed an automatic gesture label of person {u['person']} in a video, for {s:.1f}s - {e:.1f}s, and marked it wrong.
Automatic label: class "{u['label']}", receiver {json.dumps(u.get('toward'))}, description {json.dumps(u.get('desc'))}.
Class the checker picked as correct: {json.dumps(fix)}.
Checker's note (Chinese or English; "[12.3s]" is a time in the video): {json.dumps(note, ensure_ascii=False)}
Classes (pointing, showing, giving and reaching have a receiver, a person ID like P3):
{chr(10).join(f"- {k}: {DEFS[k]}" for k in GROUP)}

Write the corrected annotation of {u['person']} for {s:.1f}s - {e:.1f}s as the checker says. If the note describes what {u['person']} does without naming a class, choose the class whose definition fits that description. Answer with JSON only:
{{"pieces": [{{"start": seconds, "end": seconds, "label": class, "toward": receiver ID, "camera" for the viewer, "out of frame" for someone not in the picture, "no-ID" for a person in the picture without an ID, or null, "desc": "what {u['person']} does, from the note, or null"}}],
 "unclear": true if the note says neither the class nor what {u['person']} does, else false}}
The pieces cover {s:.1f}s - {e:.1f}s; more than one piece only where the note says the action changes at a time."""


def desc_prompt(r, p):
    """one corrected piece -> request for its description: Gemini's description rewritten to agree with the check"""
    s, e = p["start"] / FPS, (p["end"] + 1) / FPS
    rx = f', receiver {json.dumps(p["toward"])}' if p.get("toward") else ""
    return f"""An automatic description of person {r['person']} in a video, for {r['start'] / FPS:.1f}s - {(r['end'] + 1) / FPS:.1f}s, was: {json.dumps(r['orig'].get('desc'))} (automatic class "{r['orig']['label']}").
A human checker corrected it. For {s:.1f}s - {e:.1f}s the corrected annotation is: class "{p['label']}" ({DEFS.get(p['label'], '')}){rx}.
Checker's note (Chinese or English, may be empty): {json.dumps(r['note'], ensure_ascii=False)}
Rewrite the description of {r['person']} for {s:.1f}s - {e:.1f}s as one English sentence in the style of the automatic description: keep what agrees with the correction, change or drop what contradicts it, add only what the note says. Do not invent details. Answer with JSON only: {{"desc": "..."}}"""


def ask(text, retry=4):
    for attempt in range(retry + 1):
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                              params={"key": key}, timeout=120,
                              json={"contents": [{"role": "user", "parts": [{"text": text}]}],
                                    "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"}})
            if not r.ok:                                  # message only: the URL carries the API key
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            j = r.json()
            txt = "".join(x.get("text", "") for x in j["candidates"][0]["content"]["parts"] if not x.get("thought"))
            return json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        except Exception as e_:
            if attempt == retry:
                return {"error": re.sub(r"key=[^&\s'\"]+", "key=***", repr(e_))[:200]}
            time.sleep(5 * 2 ** attempt)


def piece(u, start, end, label, toward, desc):
    return dict(start=start, end=end, label=label, group=GROUP.get(label), toward=toward if GROUP.get(label) == "social" else None, desc=desc)


def main():
    jobs = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--jobs=")), 8))
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    dcache = json.load(open(DCACHE)) if os.path.exists(DCACHE) else {}
    rows, todo = [], []
    for f in sorted(glob.glob(os.path.join(RESULTS, "pack_*.json"))):
        pack = os.path.basename(f)[:-5]
        st, units = json.load(open(f)), pack_units(pack)
        for v, x in st.get("videos", {}).items():
            subj = x.get("subjects")
            for uid, r in x.get("verdicts", {}).items():
                u = units.get(v, {}).get(uid)
                if u is None or r.get("ok") is None or (subj is not None and u["person"] not in subj):
                    continue
                orig = dict(label=u["label"], toward=u.get("toward"), desc=u.get("desc"))
                row = dict(pack=pack, video=v, id=uid, src=u["src"], person=u["person"], start=u["start"], end=u["end"],
                           checker=st.get("who"), ok=r["ok"], orig=orig, fix=r.get("fix"), note=(r.get("note") or "").strip())
                if r["ok"]:
                    row.update(pieces=[piece(u, u["start"], u["end"], **orig)], unclear=False, how="kept")
                elif not row["note"]:
                    same = GROUP.get(row["fix"]) == "social" and u.get("group") == "social"
                    row.update(pieces=[piece(u, u["start"], u["end"], row["fix"], u.get("toward") if same else None, None)] if row["fix"] else [],
                               unclear=not row["fix"], how="class")
                else:
                    row["_prompt"] = prompt(u, row["fix"], row["note"])
                    todo.append(row)
                rows.append(row)
    new = [r for r in todo if r["_prompt"] not in cache]
    print(len(rows), "checked units,", len(todo), "with notes,", len(new), "to ask", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        for i, (r, res) in enumerate(zip(new, ex.map(lambda r: ask(r["_prompt"]), new))):
            if "error" not in res:
                cache[r["_prompt"]] = res
            if i % 50 == 49:                             # saved as it goes: a run cut short keeps its answers
                json.dump(cache, open(CACHE, "w"), ensure_ascii=False)
                print(i + 1, "asked", flush=True)
    json.dump(cache, open(CACHE, "w"), ensure_ascii=False)
    for r in todo:
        res = cache.get(r.pop("_prompt"))
        if res is None:
            r.update(pieces=[], unclear=True, how="error")
            continue
        ps = []
        for p in res.get("pieces") or []:
            s = max(r["start"], round(float(p.get("start", r["start"] / FPS)) * FPS))
            e = min(r["end"], round(float(p.get("end", (r["end"] + 1) / FPS)) * FPS) - 1)
            if e >= s and p.get("label") in GROUP:
                ps.append(piece(r, s, e, p["label"], p.get("toward"), p.get("desc")))
        r.update(pieces=ps, unclear=bool(res.get("unclear")) or not ps, how="note")
    for r in rows:                                       # by hand, where the model misread a note
        m = MANUAL.get(f"{r['video']}|{r['id']}")
        if m:
            r.update(pieces=[piece(r, p.get("start", r["start"]), p.get("end", r["end"]), p["label"], p.get("toward"), p.get("desc"))
                             for p in m["pieces"]], unclear=False, how="manual")
    todo = {}                                            # descriptions of corrected pieces, English, in Gemini's style
    for r in rows:
        if not r["ok"] and not r["unclear"]:
            for p in r["pieces"]:
                p["desc_from_note"] = p["desc"]
                q = desc_prompt(r, p)
                if q in dcache:
                    p["desc"] = dcache[q]
                else:
                    todo.setdefault(q, []).append(p)
    print(len(todo), "descriptions to write", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        for i, (q, res) in enumerate(zip(todo, ex.map(ask, todo))):
            if "error" not in res and res.get("desc"):
                dcache[q] = res["desc"]
                for p in todo[q]:
                    p["desc"] = res["desc"]
            if i % 50 == 49:
                json.dump(dcache, open(DCACHE, "w"), ensure_ascii=False)
                print(i + 1, "described", flush=True)
    json.dump(dcache, open(DCACHE, "w"), ensure_ascii=False)
    wrong = [r for r in rows if not r["ok"]]
    summary = dict(checked=len(rows), right=len(rows) - len(wrong), wrong=len(wrong),
                   fixed=sum(not r["unclear"] for r in wrong), unclear=sum(r["unclear"] for r in wrong),
                   split=sum(len(r["pieces"]) > 1 for r in wrong),
                   by_checker={w: dict(Counter(("right" if r["ok"] else "unclear" if r["unclear"] else "fixed") for r in rows if r["checker"] == w))
                               for w in sorted({r["checker"] for r in rows})},
                   class_changes=Counter(f"{r['orig']['label']} -> {'+'.join(sorted({p['label'] for p in r['pieces']}))}"
                                         for r in wrong if not r["unclear"]).most_common(25))
    json.dump(dict(units=rows, summary=summary), open(OUT, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
