"""AI 기억 본 실험 통계 보강 v2(v1 + compact 조건) (API 호출 없음)
입력: AI기억본실험_metrics_261213_v2_JH.csv(140행). 출력: stats_tests.csv
- 부호검정(양측, 정확), Wilcoxon 부호순위(양측, 정확, 0 제외), 대화 단위(n=10, 화자 2명 평균) 부호검정
- 대화 군집 부트스트랩 95% 신뢰구간(10,000회, 시드 20261214)
- Holm 보정은 엑셀 수식으로 계산(이 스크립트는 원 p만 출력)"""
import sys, csv
from math import comb
import numpy as np, pandas as pd

def sign_p(w, l):
    n = w + l
    if n == 0: return 1.0
    k = min(w, l); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

def wilcoxon_p(d):
    d = np.array([x for x in d if x != 0]); n = len(d)
    if n == 0: return 1.0
    r = pd.Series(np.abs(d)).rank().values  # 평균 순위(동순위 처리)
    wp = r[d > 0].sum(); scale = 2; ri = np.round(r * scale).astype(int); tot = ri.sum()
    dist = np.zeros(tot + 1); dist[0] = 1
    for v in ri:
        nd = dist.copy(); nd[v:] += dist[:tot + 1 - v]; dist = nd
    dist /= dist.sum(); obs = int(round(wp * scale)); mean = tot / 2
    dev = abs(obs - mean); idx = np.arange(tot + 1)
    return float(min(1.0, dist[np.abs(idx - mean) >= dev - 1e-9].sum()))

def boot_ci(df, col, B=10000, seed=20261214):
    rng = np.random.default_rng(seed); convs = df.conv.unique(); g = {c: df[df.conv == c][col].values for c in convs}
    est = []
    for _ in range(B):
        pick = rng.choice(convs, len(convs), replace=True)
        est.append(np.concatenate([g[c] for c in pick]).mean())
    return np.percentile(est, [2.5, 97.5])

m = pd.read_csv(sys.argv[1]); out = sys.argv[2]
k = ["conv", "speaker"]
def cell(mem, cond): return m[(m.memory == mem) & (m.condition == cond)].set_index(k)
rows = []
# 1) 자기추정 과소추정: d = 실제 누락 - 자기추정 누락 (>0 이면 과소추정)
for mem, cond in [("full", "free"), ("full", "cued"), ("full", "selfcue"), ("rag", "free"), ("rag", "cued"), ("rag", "selfcue"), ("rag_dated", "cued"), ("compact", "free"), ("compact", "cued"), ("compact", "selfcue")]:
    c = cell(mem, cond).reset_index(); c["d"] = c.true_missing - c.est_missing
    cv = c.groupby("conv").d.mean()
    lo, hi = boot_ci(c, "d")
    rows.append({"family": "과소추정", "test": f"{mem} {cond}: 실제 누락 - 자기추정 누락", "n": len(c), "mean_diff": round(c.d.mean(), 3),
                 "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "pos": int((c.d > 0).sum()), "neg": int((c.d < 0).sum()),
                 "p_sign": sign_p(int((c.d > 0).sum()), int((c.d < 0).sum())), "p_wilcoxon": wilcoxon_p(c.d.values),
                 "conv_pos": int((cv > 0).sum()), "conv_neg": int((cv < 0).sum()), "p_sign_conv": sign_p(int((cv > 0).sum()), int((cv < 0).sum()))})
# 2) 재현율 짝비교
for (m1, c1), (m0, c0) in [(("full", "cued"), ("full", "free")), (("full", "selfcue"), ("full", "free")), (("rag", "cued"), ("rag", "free")),
                           (("rag", "selfcue"), ("rag", "free")), (("rag_dated", "cued"), ("rag", "free")), (("rag_dated", "cued"), ("rag", "selfcue")),
                           (("full", "free"), ("rag", "free")),
                           (("compact", "cued"), ("compact", "free")), (("compact", "selfcue"), ("compact", "free")), (("compact", "free"), ("full", "free"))]:
    a, b = cell(m1, c1).recall, cell(m0, c0).recall
    c = pd.DataFrame({"d": a - b}).reset_index(); cv = c.groupby("conv").d.mean(); lo, hi = boot_ci(c, "d")
    rows.append({"family": "재현율", "test": f"{m1} {c1} - {m0} {c0}", "n": len(c), "mean_diff": round(c.d.mean(), 4),
                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "pos": int((c.d > 0).sum()), "neg": int((c.d < 0).sum()),
                 "p_sign": sign_p(int((c.d > 0).sum()), int((c.d < 0).sum())), "p_wilcoxon": wilcoxon_p(c.d.values),
                 "conv_pos": int((cv > 0).sum()), "conv_neg": int((cv < 0).sum()), "p_sign_conv": sign_p(int((cv > 0).sum()), int((cv < 0).sum()))})
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(pd.DataFrame(rows).to_string())
