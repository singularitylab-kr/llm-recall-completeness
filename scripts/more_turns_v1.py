"""반복 질문("더 있어?", Be exhaustive) 조건의 턴별 누적 재현율 (API 호출 없음)
입력: calls_more.jsonl, metrics.csv(gold_n). 출력: more_turns.csv. 판정 item_id를 턴별 항목 수로 턴에 배정"""
import sys, json, csv
from collections import defaultdict
import numpy as np, pandas as pd
calls, metrics, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
G = {}
for f in metrics:
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        G[(r["conv"], r["speaker"])] = int(r["gold_n"])
turn = defaultdict(dict); judge = defaultdict(list)
for l in open(calls, encoding="utf-8"):
    r = json.loads(l); t = r["tag"].split("/"); o = json.loads(r["output"])
    if t[2] != "full": continue
    k = (t[0], t[1])
    if t[3] == "free" and len(t) == 4: turn[k][0] = o
    elif t[3] == "more" and len(t) == 5 and t[4].isdigit(): turn[k][int(t[4])] = o
    elif t[3] == "more" and len(t) == 6 and t[4] == "judge": judge[k].append(o)
rows = []
for k in sorted(turn):
    n = max(turn[k]); sizes = [len(turn[k][j]["items"]) for j in range(n + 1)]; b = np.cumsum(sizes)
    ig = defaultdict(set)
    for jr in judge[k]:
        for x in jr["items"]: ig[x["item_id"]].update(i for i in x["gold_ids"] if 0 <= i < G[k])
    seen = set()
    for j in range(n + 1):
        lo = 0 if j == 0 else b[j - 1]
        for i in range(lo, b[j]): seen |= ig.get(i, set())
        rows.append(dict(conv=k[0], speaker=k[1], turn=j, n_turns=n, items=sizes[j], recall=len(seen) / G[k]))
d = pd.DataFrame(rows); d.to_csv(out, index=False, encoding="utf-8-sig")
print(d.groupby("turn").agg(n=("recall", "size"), items=("items", "mean"), recall=("recall", "mean")).round(3).to_string())
last = d.sort_values("turn").groupby(["conv", "speaker"]).tail(1); print("final", last.recall.mean())
