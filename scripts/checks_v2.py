"""AI 기억 본 실험 점검 v2(v1 + --only-cached): (A) 정답 표본 200건을 근거 턴과 대조, (B) 채점 표본 42칸을 Opus 5.5로 재채점해 Sonnet 5.5 채점과 일치도 측정.
입력: locomo10.json(해시 고정), 본 실험 calls(v1 병합본 + v2 재실행분). 본 실험 스크립트 v2를 모듈로 불러 같은 프롬프트·스키마 사용."""
import argparse, collections, csv, importlib.util, json, os, random

SEED = 20261214
GOLD_N, GOLD_CHUNK, PER_COND = 200, 20, 6
AUDIT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"],
                "properties": {"items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                    "required": ["fact_id", "verdict"],
                    "properties": {"fact_id": {"type": "integer"},
                                   "verdict": {"type": "string", "enum": ["supported", "partly_supported", "unsupported", "not_about_speaker"]}}}}}}
AUDIT_SYS = ("You check facts extracted from a conversation against the conversation turns cited as their evidence. "
             "Judge each fact only from its cited turns.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-script", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--calls", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--budget-usd", type=float, default=10.0)
    ap.add_argument("--only-cached", action="store_true")  # v2: 상한 도달 뒤 이미 끝난 칸만 집계, 새 호출 없음
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    spec = importlib.util.spec_from_file_location("mainexp", a.main_script); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    data = m.load(a.data); run = m.Runner(a.out, a.dry_run, a.budget_usd); rnd = random.Random(SEED)

    # (A) 정답 대조
    pool = []
    for cid, s in data.items():
        for spk in (s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]):
            for i, g in enumerate(m.gold(s, spk)):
                pool.append((cid, spk, i, g))
    samp = rnd.sample(pool, GOLD_N)
    turn_by = {cid: {t["dia_id"]: t for t in m.turns(s)[0]} for cid, s in data.items()}
    audit = []
    for c0 in range(0, GOLD_N, GOLD_CHUNK):
        chunk = samp[c0:c0 + GOLD_CHUNK]; parts = []
        for j, (cid, spk, i, g) in enumerate(chunk):
            ev = g["evidence"] if isinstance(g["evidence"], list) else [g["evidence"]]
            lines = "\n".join(f"  [{turn_by[cid][e]['date']}] {turn_by[cid][e]['text']}" if e in turn_by[cid] else f"  ({e}: turn not found)" for e in ev)
            parts.append(f"F{c0 + j} (speaker: {spk}): {g['fact']}\n Evidence turns:\n{lines}")
        q = ("For each fact, decide: supported (the cited turns state it), partly_supported (some detail is wrong or added), "
             "unsupported (the turns do not state it), or not_about_speaker (it is about someone else).\n\n" + "\n\n".join(parts))
        r = run.call(f"audit/{c0}", AUDIT_SYS, q, AUDIT_SCHEMA, model=m.SUBJECT)
        got = {x["fact_id"]: x["verdict"] for x in (r or {"items": []})["items"]}
        for j, (cid, spk, i, g) in enumerate(chunk):
            audit.append({"conv": cid, "speaker": spk, "gold_index": i, "fact": g["fact"],
                          "evidence": ";".join(g["evidence"] if isinstance(g["evidence"], list) else [g["evidence"]]),
                          "verdict_opus": got.get(c0 + j, "")})

    # (B) 재채점
    calls = [json.loads(l) for f in a.calls for l in open(f, encoding="utf-8")]
    subj, judge = collections.defaultdict(list), collections.defaultdict(dict)
    for r in calls:
        p = r["tag"].split("/")
        key = tuple(p[:4])
        if len(p) >= 5 and p[4] == "judge":
            judge[key][int(p[5])] = json.loads(r["output"])
        elif p[3] in ("free", "cued", "selfcue") and not r["tag"].endswith("/assess") and r["tag"] != "/".join(p[:4]) + "/selfcue/gen" and not (len(p) == 5 and p[4] == "gen"):
            subj[key].append(json.loads(r["output"])["items"])
    bycond = collections.defaultdict(list)
    for k in judge:
        bycond[(k[2], k[3])].append(k)
    cells = [k for c in sorted(bycond) for k in rnd.sample(sorted(bycond[c]), PER_COND)]
    item_rows, cell_rows = [], []
    for (cid, spk, mem, cond) in cells:
        s = data[cid]; ts, nums = m.turns(s); sa, sb = s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]
        full_sys = m.SYS_FULL.format(a=sa, b=sb, n=len(nums), t=m.render(ts))
        g = m.gold(s, spk); items = [x for lst in subj[(cid, spk, mem, cond)] for x in lst]
        gl = "\n".join(f"G{i}: {x['fact']}" for i, x in enumerate(g))
        tags = [f"rejudge/{cid}/{spk}/{mem}/{cond}/{c0}" for c0 in range(0, len(items), m.JUDGE_CHUNK)]
        if a.only_cached and any(t not in run.cache for t in tags):
            continue
        old = {x["item_id"]: x for c0 in judge[(cid, spk, mem, cond)] for x in judge[(cid, spk, mem, cond)][c0]["items"]}
        new = {}
        for c0 in range(0, len(items), m.JUDGE_CHUNK):
            chunk = items[c0:c0 + m.JUDGE_CHUNK]
            il = "\n".join(f"I{c0 + j}: ({x['date']}) {x['fact']}" for j, x in enumerate(chunk))
            jq = (f"Gold facts about {spk}:\n{gl}\n\nRecalled items:\n{il}\n\nFor each recalled item give the ids of "
                  f"gold facts it states (integers, may be several or none) and a label: matches_gold, "
                  f"supported_not_in_gold (true per the conversations but no gold fact covers it), or unsupported.")
            jr = run.call(f"rejudge/{cid}/{spk}/{mem}/{cond}/{c0}", full_sys, jq, m.JUDGE_SCHEMA, model=m.SUBJECT)
            for x in (jr or {"items": []})["items"]:
                new[x["item_id"]] = x
        if run.dry:
            continue
        mo = set(i for x in old.values() for i in x["gold_ids"] if 0 <= i < len(g))
        mn = set(i for x in new.values() for i in x["gold_ids"] if 0 <= i < len(g))
        for i, it in enumerate(items):
            o, n = old.get(i, {}), new.get(i, {})
            item_rows.append({"conv": cid, "speaker": spk, "memory": mem, "condition": cond, "item_id": i, "fact": it["fact"],
                              "label_sonnet": o.get("label", ""), "label_opus": n.get("label", ""),
                              "gold_sonnet": " ".join(map(str, sorted(o.get("gold_ids", [])))),
                              "gold_opus": " ".join(map(str, sorted(n.get("gold_ids", []))))})
        cell_rows.append({"conv": cid, "speaker": spk, "memory": mem, "condition": cond, "gold_n": len(g), "items_n": len(items),
                          "recall_sonnet": round(len(mo) / len(g), 4), "recall_opus": round(len(mn) / len(g), 4),
                          "gold_overlap_jaccard": round(len(mo & mn) / len(mo | mn), 4) if mo | mn else 1.0})
    if run.dry:
        print(f"[dry-run] 호출 {run.calls}회, 정답 표본 {len(samp)}건, 재채점 칸 {len(cells)}개, 입력 글자 {dict(run.est_chars)}")
        return
    for name, rows in (("gold_audit.csv", audit), ("rejudge_items.csv", item_rows), ("rejudge_cells.csv", cell_rows)):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"완료: 호출 {run.calls}회(재사용 {run.reused}), 비용 약 ${run.cost:.2f}")


if __name__ == "__main__":
    main()
