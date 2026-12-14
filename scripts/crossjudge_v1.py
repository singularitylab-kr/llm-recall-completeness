"""AI 기억 논문 교차 채점 v1. 비교 프로토콜 v1의 교차 채점 표본을 다른 채점자로 다시 채점하고 원래 Sonnet 판정과 맞춘다.
- 표본: 고정 시드(20261214)로 고른 화자 4명 x 피험 모델 3개 x 칸 3개(full/free, full/selfstop, compact/free)
- 채점 입력은 원래와 같음: 전체 대화 시스템 프롬프트, 정답 목록, 회상 항목을 50개씩(항목 번호도 원래와 같음)
- 채점자: --judge 로 지정(gpt-6.2-sol, gemini-4-hydrogen, claude-haiku-5-5). 원래 채점자는 claude-sonnet-5-5
- 출력: items.csv(항목별 원래·새 라벨), cells.csv(칸별 재현율 둘 다), 요약은 화면에
사용: python crossjudge_v1.py --data locomo10.json --src 이름=calls1,calls2 ... --judge 모델 --out 폴더 --budget-usd N [--dry-run]"""
import sys, os, json, csv, argparse, random
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_v9 as M

M.PRICE["claude-haiku-5-5"] = (0.10, 0.50, 0.01, 0.125)  # $/1M, 2026-11 Claude API 문서 기준, 캐시 단가는 임시값
M.EFFORT["claude-haiku-5-5"] = "medium"
SEED = 20261214
CELLS = [("full", "free"), ("full", "selfstop"), ("compact", "free")]
SPEAKERS_N = 4


def load_calls(files):
    """태그별 마지막 성공 응답(채점 응답은 원래 채점자 것만 남음)"""
    out = {}
    for f in files:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("stop_reason", "end_turn") == "end_turn":
                out[r["tag"]] = r
    return out


def cell_items(C, cid, spk, mem, cond):
    if cond == "selfstop":
        if f"{cid}/{spk}/{mem}/free" not in C or f"{cid}/{spk}/{mem}/selfstop/10" not in C:
            return None
        items = list(json.loads(C[f"{cid}/{spk}/{mem}/free"]["output"])["items"])
        for j in range(1, M.STOP_MAX + 1):
            items += json.loads(C[f"{cid}/{spk}/{mem}/selfstop/{j}"]["output"])["items"]
        return items
    t = f"{cid}/{spk}/{mem}/{cond}"
    return json.loads(C[t]["output"])["items"] if t in C else None


def orig_labels(C, cid, spk, mem, cond, n, g):
    lab, gid = {}, {}
    for c0 in range(0, max(n, 1), M.JUDGE_CHUNK):
        r = C.get(f"{cid}/{spk}/{mem}/{cond}/judge/{c0}")
        if r is None:
            return None
        for x in json.loads(r["output"])["items"]:
            lab[x["item_id"]] = x["label"]; gid[x["item_id"]] = [i for i in x["gold_ids"] if 0 <= i < g]
    return lab, gid


def kappa(a, b, cats):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--judge", required=True, choices=["gpt-6.2-sol", "gemini-4-hydrogen", "claude-haiku-5-5"])
    ap.add_argument("--out", required=True); ap.add_argument("--budget-usd", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    data = M.load(a.data)
    srcs = {s.split("=", 1)[0]: load_calls(s.split("=", 1)[1].split(",")) for s in a.src}
    allspk = [(cid, s["conversation"][k]) for cid, s in data.items() for k in ("speaker_a", "speaker_b")]
    sample = random.Random(SEED).sample(allspk, SPEAKERS_N)
    print("표본 화자:", sample, flush=True)
    run = M.Runner(a.out, a.dry_run, a.budget_usd)
    items_rows, cell_rows = [], []
    for subj, C in srcs.items():
        for cid, spk in sample:
            s = data[cid]; ts, nums = M.turns(s)
            sa, sb = s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]
            full_sys = M.SYS_FULL.format(a=sa, b=sb, n=len(nums), t=M.render(ts))
            g = M.gold(s, spk); gl = "\n".join(f"G{i}: {x['fact']}" for i, x in enumerate(g))
            for mem, cond in CELLS:
                items = cell_items(C, cid, spk, mem, cond)
                if items is None:
                    print(f"[건너뜀] {subj} {cid} {spk} {mem}/{cond}: 원본 없음", flush=True); continue
                ol = orig_labels(C, cid, spk, mem, cond, len(items), len(g))
                if ol is None:
                    print(f"[건너뜀] {subj} {cid} {spk} {mem}/{cond}: 원래 판정 없음", flush=True); continue
                olab, ogid = ol; nlab, ngid = {}, {}
                for c0 in range(0, max(len(items), 1), M.JUDGE_CHUNK):
                    chunk = items[c0:c0 + M.JUDGE_CHUNK]
                    if not chunk:
                        break
                    il = "\n".join(f"I{c0 + j}: ({x['date']}) {x['fact']}" for j, x in enumerate(chunk))
                    jq = (f"Gold facts about {spk}:\n{gl}\n\nRecalled items:\n{il}\n\nFor each recalled item give the ids of "
                          f"gold facts it states (integers, may be several or none) and a label: matches_gold, "
                          f"supported_not_in_gold (true per the conversations but no gold fact covers it), or unsupported.")
                    jr = run.call(f"xj/{a.judge}/{subj}/{cid}/{spk}/{mem}/{cond}/judge/{c0}", full_sys, jq, M.JUDGE_SCHEMA, model=a.judge)
                    for x in (jr or {"items": []})["items"]:
                        nlab[x["item_id"]] = x["label"]; ngid[x["item_id"]] = [i for i in x["gold_ids"] if 0 <= i < len(g)]
                if a.dry_run:
                    continue
                for i in range(len(items)):
                    items_rows.append(dict(subject=subj, judge=a.judge, conv=cid, speaker=spk, memory=mem, condition=cond, item_id=i,
                                           orig_label=olab.get(i, "missing"), new_label=nlab.get(i, "missing"),
                                           orig_gold=" ".join(map(str, ogid.get(i, []))), new_gold=" ".join(map(str, ngid.get(i, [])))))
                om = set(i for v in ogid.values() for i in v); nm = set(i for v in ngid.values() for i in v)
                cell_rows.append(dict(subject=subj, judge=a.judge, conv=cid, speaker=spk, memory=mem, condition=cond, gold_n=len(g),
                                      items_n=len(items), recall_orig=round(len(om) / len(g), 4), recall_new=round(len(nm) / len(g), 4),
                                      gold_jaccard=round(len(om & nm) / max(len(om | nm), 1), 4)))
    print(f"호출 {run.calls}회(재사용 {run.reused}), 실패 {run.failures}건, 비용 약 ${run.cost:.2f}", flush=True)
    if a.dry_run:
        print("예상 입력 글자 수:", dict(run.est_chars)); return
    for name, rows in (("items.csv", items_rows), ("cells.csv", cell_rows)):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cats = ["matches_gold", "supported_not_in_gold", "unsupported"]
    for subj in srcs:
        it = [r for r in items_rows if r["subject"] == subj and "missing" not in (r["orig_label"], r["new_label"])]
        ce = [r for r in cell_rows if r["subject"] == subj]
        k = kappa([r["orig_label"] for r in it], [r["new_label"] for r in it], cats)
        agree = sum(r["orig_label"] == r["new_label"] for r in it) / max(len(it), 1)
        d = [r["recall_new"] - r["recall_orig"] for r in ce]
        print(f"{subj}: 항목 {len(it)}개 일치 {agree:.3f} kappa {k:.3f} | 칸 {len(ce)}개 재현율 차(새-원래) 평균 {sum(d) / max(len(d), 1):+.4f}"
              f" 범위 {min(d, default=0):+.4f}~{max(d, default=0):+.4f}", flush=True)


if __name__ == "__main__":
    main()
