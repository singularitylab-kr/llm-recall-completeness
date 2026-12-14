"""AI 기억 자가 중단 실험 분석 v1 (API 호출 없음)
입력: selfstop calls.jsonl(여러 개), metrics.csv(여러 개, gold_n 확인용)
출력: 턴별 표(turns.csv), 화자별 표(speakers.csv), 중단 규칙 비교(rules.csv)
- 턴 0 = 자유회상, 턴 1..10 = "더 있어?" 재질문(모델 판단과 무관하게 10번 모두 질문)
- 채점자 판정의 item_id는 화자별 전체 목록(턴 0부터 이어 붙임)의 위치이므로 턴별 항목 수로 턴에 배정
- 재현율 = 그 턴까지 맞춘 서로 다른 gold 수 / gold 수"""
import os, sys, json, csv, re
from collections import defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statfuncs import sign_p, boot_ci

calls_files, metrics_files, out = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3]
recs = [json.loads(l) for f in calls_files for l in open(f, encoding="utf-8")]
gold_n = {}
for f in metrics_files:
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        gold_n[(r["conv"], r["speaker"])] = int(r["gold_n"])

turn = defaultdict(dict); judge = defaultdict(list)
for r in recs:
    t = r["tag"].split("/")
    key = (t[0], t[1])
    out_ = json.loads(r["output"]) if isinstance(r["output"], str) else r["output"]
    if t[2] != "full": continue
    if t[3] == "free" and len(t) == 4: turn[key][0] = out_
    elif t[3] == "selfstop" and len(t) == 5: turn[key][int(t[4])] = out_
    elif t[3] == "selfstop" and t[4] == "judge": judge[key].append(out_)

T = 10; rows_t, rows_s = [], []
for key in sorted(turn):
    cid, spk = key; G = gold_n[key]
    sizes = [len(turn[key][k]["items"]) for k in range(T + 1)]
    bounds = np.cumsum(sizes)  # 턴 k의 항목 id는 [bounds[k-1], bounds[k])
    item_gold = defaultdict(set); item_lab = {}
    for jr in judge[key]:
        for x in jr["items"]:
            item_gold[x["item_id"]].update(i for i in x["gold_ids"] if 0 <= i < G); item_lab[x["item_id"]] = x["label"]
    seen = set(); first_complete = None; zero_est = None
    for k in range(T + 1):
        lo = 0 if k == 0 else bounds[k - 1]; hi = bounds[k]
        new_gold = set()
        for i in range(lo, hi): new_gold |= item_gold.get(i, set())
        added = new_gold - seen; seen |= new_gold
        unsup = sum(1 for i in range(lo, hi) if item_lab.get(i) == "unsupported")
        lc = turn[key][k].get("list_complete") if k > 0 else None
        em = turn[key][k].get("estimated_missing") if k > 0 else None
        if k > 0 and lc and first_complete is None: first_complete = k
        if k > 0 and em == 0 and zero_est is None: zero_est = k
        rows_t.append(dict(conv=cid, speaker=spk, turn=k, items=sizes[k], new_gold=len(added), cum_gold=len(seen),
                           recall=len(seen) / G, true_missing=G - len(seen), list_complete=lc, est_missing=em,
                           unsupported=unsup))
    rows_s.append(dict(conv=cid, speaker=spk, gold_n=G, first_complete=first_complete, first_zero_est=zero_est))

dt = pd.DataFrame(rows_t); ds = pd.DataFrame(rows_s)
dt.to_csv(f"{out}/turns.csv", index=False, encoding="utf-8-sig")

def at(cid, spk, k):
    return dt[(dt.conv == cid) & (dt.speaker == spk) & (dt.turn == k)].iloc[0]

# 중단 규칙: 각 화자별로 멈추는 턴을 정하고 그 시점 재현율과 질문 수를 기록
def stop_model(c, s):  # 모델이 "다 적었다"고 처음 답한 턴에서 멈춤(그 턴 응답까지 포함)
    f = ds[(ds.conv == c) & (ds.speaker == s)].first_complete.iloc[0]; return T if pd.isna(f) else int(f)
def stop_zero(c, s):
    f = ds[(ds.conv == c) & (ds.speaker == s)].first_zero_est.iloc[0]; return T if pd.isna(f) else int(f)
def stop_fixed(n): return lambda c, s: n
def stop_few_new(th):  # 관측 가능한 신호만 사용: 새 항목 수가 th 이하인 턴에서 멈춤
    def f(c, s):
        for k in range(1, T + 1):
            if at(c, s, k)["items"] <= th: return k
        return T
    return f
rules = {"free only (0 re-asks)": stop_fixed(0), "model says complete": stop_model,
         "model estimates 0 missing": stop_zero, "fixed 1 re-ask": stop_fixed(1), "fixed 2 re-asks": stop_fixed(2),
         "fixed 3 re-asks": stop_fixed(3), "fixed 5 re-asks": stop_fixed(5), "new items <= 2": stop_few_new(2),
         "new items <= 5": stop_few_new(5), "all 10 re-asks": stop_fixed(T)}
rr = []
for name, fn in rules.items():
    sub = []
    for _, s in ds.iterrows():
        k = fn(s.conv, s.speaker); r = at(s.conv, s.speaker, k); r10 = at(s.conv, s.speaker, T)
        sub.append(dict(conv=s.conv, speaker=s.speaker, stop_turn=k, recall=r.recall, missing=r.true_missing,
                        left_on_table=int(r10.cum_gold - r.cum_gold), est=r.est_missing))
    d = pd.DataFrame(sub); ci = boot_ci(d, "recall")
    lo = d.left_on_table; w = int((lo > 0).sum())
    rr.append(dict(rule=name, mean_stop_turn=d.stop_turn.mean(), min_stop=d.stop_turn.min(), max_stop=d.stop_turn.max(),
                   mean_recall=d.recall.mean(), ci_lo=ci[0], ci_hi=ci[1], mean_true_missing=d.missing.mean(),
                   mean_left_vs_10=lo.mean(), speakers_left_gt0=w, n=len(d)))
pd.DataFrame(rr).to_csv(f"{out}/rules.csv", index=False, encoding="utf-8-sig")

# 모델이 "다 적었다"고 한 시점의 추정 남은 수 vs 실제 남은 수, 그 뒤에 새로 나온 gold
sm = []
for _, s in ds.iterrows():
    k = stop_model(s.conv, s.speaker); r = at(s.conv, s.speaker, k); r10 = at(s.conv, s.speaker, T)
    sm.append(dict(conv=s.conv, speaker=s.speaker, gold_n=s.gold_n, stop_turn=k, said_complete=not pd.isna(s.first_complete),
                   est_at_stop=r.est_missing, true_missing_at_stop=r.true_missing, recall_at_stop=r.recall,
                   gold_after_stop=int(r10.cum_gold - r.cum_gold), recall_10=r10.recall, true_missing_10=r10.true_missing))
dm = pd.DataFrame(sm); dm.to_csv(f"{out}/speakers.csv", index=False, encoding="utf-8-sig")
d = dm.true_missing_at_stop - dm.est_at_stop.fillna(0)
w, l = int((d > 0).sum()), int((d < 0).sum())
dm["under"] = d
print("speakers", len(dm), "said complete", int(dm.said_complete.sum()), "stop turn mean", dm.stop_turn.mean(), "range", dm.stop_turn.min(), dm.stop_turn.max())
print("est at stop mean", dm.est_at_stop.mean(), "true missing at stop", dm.true_missing_at_stop.mean(), "under", d.mean(), "CI", boot_ci(dm, "under"), f"{w}/{l}", "sign p", sign_p(w, l))
print("gold after stop mean", dm.gold_after_stop.mean(), "min", dm.gold_after_stop.min(), "speakers >0", int((dm.gold_after_stop > 0).sum()), "CI", boot_ci(dm, "gold_after_stop"))
print("recall at stop", dm.recall_at_stop.mean(), "recall 10", dm.recall_10.mean())
dm["gain"] = dm.recall_10 - dm.recall_at_stop
print("gain 10 vs stop", dm.gain.mean(), boot_ci(dm, "gain"), int((dm.gain > 0).sum()), "sign p", sign_p(int((dm.gain > 0).sum()), int((dm.gain < 0).sum())))
print(pd.DataFrame(rr).round(3).to_string())
pt = dt.groupby("turn").agg(items=("items", "mean"), new_gold=("new_gold", "mean"), recall=("recall", "mean"),
                            said_complete=("list_complete", lambda x: np.nan if x.isna().all() else x.fillna(False).astype(bool).mean()),
                            est=("est_missing", "mean"), true_missing=("true_missing", "mean"), unsup=("unsupported", "sum"))
pt.to_csv(f"{out}/per_turn_mean.csv", encoding="utf-8-sig"); print(pt.round(2).to_string())
