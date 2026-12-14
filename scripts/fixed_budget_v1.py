"""고정 재질문 예산(+k회) 규칙의 재현율과 피험 비용 (API 호출 없음, 전체 문맥 'more' 조건)
사용: python fixed_budget_v1.py out.csv model=more_turns.csv=calls.jsonl ..."""
import sys, json, hashlib, os, collections
import pandas as pd
out = sys.argv[1]; rows = []
for spec in sys.argv[2:]:
    m, mt, calls = spec.split("=")
    for p in (mt, calls): print("SHA-256", hashlib.sha256(open(p, "rb").read()).hexdigest(), os.path.basename(p))
    d = pd.read_csv(mt, encoding="utf-8-sig")
    cost = collections.defaultdict(float)
    for l in open(calls, encoding="utf-8"):
        r = json.loads(l); t = r["tag"].split("/")
        if len(t) < 4 or t[2] != "full" or "judge" in t or "assess" in t: continue
        if t[3] == "free" and len(t) == 4: cost[(t[0], t[1], 0)] += r["cost_usd"]
        elif t[3] == "more" and len(t) == 5 and t[4].isdigit(): cost[(t[0], t[1], int(t[4]))] += r["cost_usd"]
    for (c, s), g in d.groupby(["conv", "speaker"]):
        g = g.sort_values("turn"); rec = dict(zip(g.turn, g.recall)); mx = max(rec)
        for k in (0, 1, 2, 3, 5):
            kk = min(k, mx)
            rows.append({"model": m, "conv": c, "speaker": s, "budget": k, "recall": rec[kk],
                         "cost_usd": sum(cost.get((c, s, i), 0.0) for i in range(kk + 1)), "turns_available": mx})
df = pd.DataFrame(rows); df.to_csv(out.replace(".csv", "_speakers.csv"), index=False, encoding="utf-8-sig")
agg = df.groupby(["model", "budget"]).agg(recall=("recall", "mean"), cost_usd=("cost_usd", "mean"), capped=("turns_available", lambda x: 0)).reset_index()
agg["capped"] = [int((df[(df.model == r.model)].groupby(["conv", "speaker"]).turns_available.first() < r.budget).sum()) for r in agg.itertuples()]
agg.to_csv(out, index=False, encoding="utf-8-sig"); print(agg.round(3).to_string())
