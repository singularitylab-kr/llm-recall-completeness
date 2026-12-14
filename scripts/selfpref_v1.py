# 교차 채점 자기 회사 편향 정리: 채점자 x 피험 모델별 재현율 차(새 채점자 - Sonnet)와 항목 일치도
import pandas as pd, glob, os, sys
def cohen_kappa_score(a, b):
    a = list(a); b = list(b); n = len(a); labs = set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po - pe) / (1 - pe)
P = sys.argv[1]; OUT = sys.argv[2]
fam = {'claude': 'claude', 'gpt': 'gpt', 'gemini': 'gemini'}
rows = []
for d in sorted(x for x in glob.glob(P + '/*_*/') if 'results' not in x):
    j, s = os.path.basename(d.rstrip('/')).split('_')
    c = pd.read_csv(d + 'cells.csv', encoding='utf-8-sig'); it = pd.read_csv(d + 'items.csv', encoding='utf-8-sig')
    diff = (c.recall_new - c.recall_orig)
    rows.append(dict(judge_family=j, judge_model=c.judge.iloc[0], subject=s, cells=len(c), items=len(it),
                     agree=round((it.orig_label == it.new_label).mean(), 3),
                     kappa=round(cohen_kappa_score(it.orig_label, it.new_label), 3),
                     recall_diff_mean=round(diff.mean(), 4), recall_diff_min=round(diff.min(), 4), recall_diff_max=round(diff.max(), 4)))
df = pd.DataFrame(rows)
# 자기 회사 편향: 같은 회사 피험에 대한 재현율 차 - 다른 회사 피험에 대한 재현율 차 평균
sp = []
for j, g in df.groupby('judge_family'):
    own = g[g.subject == j].recall_diff_mean.iloc[0]; oth = g[g.subject != j].recall_diff_mean.mean()
    sp.append(dict(judge_family=j, own=own, others=round(oth, 4), self_preference=round(own - oth, 4)))
df.to_csv(OUT + '/selfpref_matrix.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(sp).to_csv(OUT + '/selfpref_summary.csv', index=False, encoding='utf-8-sig')
print(df.to_string()); print(pd.DataFrame(sp).to_string())
