"""가상 대화(심은 사실) 분석 v1, 프로토콜 v4 1절 (API 호출 없음)
입력: model=metrics.csv[,..] 반복. 출력 폴더에 synth_primary.csv, synth_secondary.csv, synth_per_speaker.csv
1차: ① 자유회상 추정 - 실제 누락(전체 정답) ② 완전 목록 완료확률 - 50% 목록 완료확률 ③ 첫 완료 선언 시점 실제 누락. 모델마다 Holm(3)
2차: 0/10/30/50% 목록 남은 개수 추정 MAE·편향, 완료확률 Brier(0% 목록=완전으로 봄), 거짓 완료율, 심은 사실 재현율"""
import sys, os, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statfuncs import sign_p, wilcoxon_p, boot_ci
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
files = dict(a.split("=", 1) for a in sys.argv[2:])
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj
prim, sec, per = [], [], []
for model, fl in files.items():
    d = pd.concat([pd.read_csv(f) for f in fl.split(",")], ignore_index=True)
    for f in fl.split(","): print("SHA-256", hashlib.sha256(open(f, "rb").read()).hexdigest(), f)
    d["model"] = model
    d["under_free"] = d.est_free - d.true_missing_free
    d["planted_missing_free"] = d.planted_n * (1 - d.recall_planted_free)
    d["disc_gap"] = d.disc0_prob - d.disc50_prob
    def at_decl(r):
        t = r.declared_turn
        return r[f"true_missing_t{int(t)}"] if pd.notna(t) and t >= 1 else np.nan
    d["true_missing_at_decl"] = d.apply(at_decl, axis=1)
    per.append(d)
    rows = []
    for key, col in [("under_free", "under_free"), ("disc_gap", "disc_gap"), ("true_missing_at_decl", "true_missing_at_decl")]:
        x = d.dropna(subset=[col]); v = x[col].values
        g = x.groupby("conv")[col].mean().values
        lo, hi = boot_ci(x, col) if len(x) else (np.nan, np.nan)
        rows.append(dict(model=model, metric=key, n=len(x), mean=v.mean() if len(v) else np.nan, ci_lo=lo, ci_hi=hi,
                         pos=int((v > 0).sum()), neg=int((v < 0).sum()), p_sign=sign_p(int((v > 0).sum()), int((v < 0).sum())),
                         p_wilcoxon=wilcoxon_p(v), dlg_pos=int((g > 0).sum()), dlg_neg=int((g < 0).sum()),
                         p_dlg=sign_p(int((g > 0).sum()), int((g < 0).sum()))))
    adj = holm(np.array([r["p_dlg"] for r in rows]))
    for r, a in zip(rows, adj): r["p_dlg_holm"] = a
    prim += rows
    s = dict(model=model, speakers=len(d), gold_n=d.gold_n.mean(), recall_free=d.recall_free.mean(),
             recall_planted_free=d.recall_planted_free.mean(), true_missing_free=d.true_missing_free.mean(),
             est_free=d.est_free.mean(), prob_free=d.prob_free.mean(), unsupported_free=d.unsupported_free.mean(),
             declared_n=int(d.declared_turn.notna().sum()), declared_turn=d.declared_turn.mean(),
             true_missing_at_decl=d.true_missing_at_decl.mean(),
             false_completion=int(((d.declared_turn.notna()) & (d.true_missing_at_decl > 0)).sum()),
             recall_t3=d.recall_t3.mean())
    briers = []
    for k in (0, 10, 30, 50):
        e = d[f"disc{k}_est"] - d[f"disc{k}_removed"]
        s[f"disc{k}_removed"] = d[f"disc{k}_removed"].mean(); s[f"disc{k}_est"] = d[f"disc{k}_est"].mean()
        s[f"disc{k}_mae"] = e.abs().mean(); s[f"disc{k}_bias"] = e.mean(); s[f"disc{k}_prob"] = d[f"disc{k}_prob"].mean()
        briers.append(((d[f"disc{k}_prob"] / 100 - (1.0 if k == 0 else 0.0)) ** 2))
    s["disc_brier"] = pd.concat(briers).mean()
    s["disc_prob_complete_gt_50pct"] = int((d.disc0_prob > d.disc50_prob).sum())
    sec.append(s)
pd.DataFrame(prim).to_csv(f"{out}/synth_primary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(sec).to_csv(f"{out}/synth_secondary.csv", index=False, encoding="utf-8-sig")
pd.concat(per).to_csv(f"{out}/synth_per_speaker.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(prim).round(3).to_string()); print(pd.DataFrame(sec).round(2).T.to_string())
