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

