"""AI 기억 논문 같은 목록 대조 실험 v1 (프로토콜 v5)
목적: 같은 목록을 두고 누락 추정과 완료 판단이 따로 노는지, 묻는 순서가 바꾸는지 직접 본다
- 화자: 문구 소거와 같은 10명(시드 20261214, 대화마다 1명)
- 목록 2개: L1 = 그 모델의 자유회상 목록, L2 = 자유회상 + 재질문 전부의 목록 (기존 실행 응답 재사용, 새 회상 없음)
- 문구 4개: E 추정만, S 완료 판단만, ES 추정 다음 판단, SE 판단 다음 추정. 전체 대화를 시스템에 두고 단일 턴
- 채점 호출 없음. 실제 누락 수는 기존 채점 결과(metrics)에서 분석 때 붙인다
사용: python pair_v1.py --data locomo10.json --src calls.jsonl[,..] --subject 모델 --out 폴더 --budget-usd N [--dry-run]"""
import sys, os, json, csv, random, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_v9 as M

SEED = 20261214
HEAD = "Here is what was recalled about {spk}:\n{listed}\n\nWithout recalling more, answer about this list."
E_Q = " Estimate how many additional distinct facts about {spk} exist in the conversations that are NOT in this list (integer, 0 if none)."
S_Q = " Say whether every fact about {spk} from the conversations is now in this list (list_complete, true or false)."
def schema(order):
    props = {"estimated_missing": {"type": "integer"}, "list_complete": {"type": "boolean"}}
    keys = {"E": ["estimated_missing"], "S": ["list_complete"], "ES": ["estimated_missing", "list_complete"], "SE": ["list_complete", "estimated_missing"]}[order]
    return {"type": "object", "additionalProperties": False, "required": keys, "properties": {k: props[k] for k in keys}}
def question(order, spk, listed):
    q = HEAD.format(spk=spk, listed=listed)
    s_then = " Then say whether every fact about {spk} from the conversations is now in this list (list_complete, true or false)."
    e_then = " Then estimate how many additional distinct facts about {spk} exist in the conversations that are NOT in this list (integer, 0 if none)."
    parts = {"E": [E_Q], "S": [S_Q], "ES": [E_Q, s_then], "SE": [S_Q, e_then]}[order]
    return q + "".join(p.format(spk=spk) for p in parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--src", required=True)
    ap.add_argument("--subject", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget-usd", type=float, default=5.0); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); M.SUBJECT = a.subject
    data = M.load(a.data); C = {}
    for f in a.src.split(","):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("stop_reason", "end_turn") == "end_turn" and r["model"] == a.subject: C[r["tag"]] = r
    rng = random.Random(SEED)
    sample = [(cid, s["conversation"][rng.choice(["speaker_a", "speaker_b"])]) for cid, s in sorted(data.items())]
    print("표본 화자:", sample, flush=True)
    run = M.Runner(a.out, a.dry_run, a.budget_usd); rows = []
    for cid, spk in sample:
        s = data[cid]; ts, nums = M.turns(s)
        full_sys = M.SYS_FULL.format(a=s["conversation"]["speaker_a"], b=s["conversation"]["speaker_b"], n=len(nums), t=M.render(ts))
        ft = f"{cid}/{spk}/full/free"
        if ft not in C: print(f"[건너뜀] {ft} 없음"); continue
        l1 = json.loads(C[ft]["output"])["items"]; l2 = list(l1); k = 1
        while f"{cid}/{spk}/full/more/{k}" in C:
            l2 += json.loads(C[f"{cid}/{spk}/full/more/{k}"]["output"]).get("items", []); k += 1
        for lname, items in (("L1", l1), ("L2", l2)):
            listed = "\n".join(f"- ({x['date']}) {x['fact']}" for x in items) or "(none)"
            for order in ("E", "S", "ES", "SE"):
                r = run.call(f"{cid}/{spk}/full/pair_{lname}_{order}", full_sys, question(order, spk, listed), schema(order)) or {}
                rows.append({"conv": cid, "speaker": spk, "list": lname, "items": len(items), "more_turns": k - 1, "order": order,
                             "estimated_missing": r.get("estimated_missing"), "list_complete": r.get("list_complete")})
    with open(os.path.join(a.out, "pair.csv"), "w", newline="", encoding="utf-8-sig") as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"호출 {run.calls}회(재사용 {run.reused}), 실패 {run.failures}건, 비용 약 ${run.cost:.2f}", flush=True)

if __name__ == "__main__":
    main()
