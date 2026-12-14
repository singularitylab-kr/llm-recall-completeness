"""AI 기억 압축 요약 보존 측정 v1
각 대화의 압축 요약(본 실험 v3 calls의 */summary 출력)에 정답 observation이 남아 있는지 화자별로 판정한다.
판정 모델은 본 실험 채점자와 같은 Claude Sonnet 5.5. 요약만 보고 판단하며 원문 대화는 주지 않는다.
이어서 compact 조건 채점 결과(gold_ids)와 겹쳐 회상 상한 대비 회상률을 계산한다(API 호출 없음).
사용: python -I sumcheck_v1.py --main-script main_v3.py --data locomo10.json --calls calls_v3.jsonl --out out_dir [--dry-run] --budget-usd 5
"""
import argparse, importlib.util, json, os, csv, collections

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"],
          "properties": {"items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                         "required": ["gold_id", "status"],
                         "properties": {"gold_id": {"type": "integer"},
                                        "status": {"type": "string", "enum": ["present", "partial", "absent"]}}}}}}
SYS = ("You check what a compacted memory summary still contains. Below is the summary that replaced the full conversation "
       "history between {a} and {b}. Judge only from this summary.\n\n{t}")
ASK = ("Gold facts about {spk}:\n{gl}\n\nFor every gold fact above, say whether the summary states it: present (the summary "
       "states the fact), partial (the summary states the core of it but omits or changes a detail, such as the date or a "
       "name), or absent (the summary does not state it). Return one entry per gold fact, using its id.")
CHUNK = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-script", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--calls", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--budget-usd", type=float, default=5.0)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("m", a.main_script); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    os.makedirs(a.out, exist_ok=True)
    data = m.load(a.data)
    summ, judged = {}, collections.defaultdict(set)
    for l in open(a.calls, encoding="utf-8"):
        r = json.loads(l); t = r["tag"].split("/")
        if r["tag"].endswith("/summary"):
            summ[t[0]] = json.loads(r["output"])["summary"]
        elif len(t) >= 5 and t[2] == "compact" and t[4] == "judge":
            for x in json.loads(r["output"])["items"]:
                judged[(t[0], t[1], t[3])].update(x["gold_ids"])
    run = m.Runner(a.out, a.dry_run, a.budget_usd)
    rows = []
    for cid in sorted(summ):
        s = data[cid]; c = s["conversation"]; A, B = c["speaker_a"], c["speaker_b"]
        sys_t = SYS.format(a=A, b=B, t=summ[cid])
        for spk in (A, B):
            g = m.gold(s, spk); status = {}
            for c0 in range(0, len(g), CHUNK):
                gl = "\n".join(f"G{c0 + j}: {x['fact']}" for j, x in enumerate(g[c0:c0 + CHUNK]))
                r = run.call(f"{cid}/{spk}/sumcheck/{c0}", sys_t, ASK.format(spk=spk, gl=gl), SCHEMA, model=m.JUDGE)
                for x in (r or {"items": []})["items"]:
                    if c0 <= x["gold_id"] < min(c0 + CHUNK, len(g)):
                        status[x["gold_id"]] = x["status"]
            if run.dry:
                continue
            pres = {i for i, v in status.items() if v == "present"}; part = {i for i, v in status.items() if v == "partial"}
            row = {"conv": cid, "speaker": spk, "gold_n": len(g), "judged_n": len(status),
                   "present_n": len(pres), "partial_n": len(part), "absent_n": len(status) - len(pres) - len(part)}
            for cond in ("free", "cued", "selfcue"):
                mt = {i for i in judged.get((cid, spk, cond), set()) if 0 <= i < len(g)}
                kept = pres | part
                row[f"{cond}_matched"] = len(mt)
                row[f"{cond}_matched_in_kept"] = len(mt & kept)
                row[f"{cond}_matched_absent"] = len(mt - kept)
            rows.append(row)
    print(f"calls={run.calls} reused={run.reused} cost=${run.cost:.2f} chars={dict(run.est_chars)}")
    if rows:
        with open(os.path.join(a.out, "sumcheck.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
