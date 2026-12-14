# 자기추정 보정 지표: 모델 x 메모리, 자유회상 직후 자기평가 기준
# MAE, 부호 있는 편향(추정-실제), 정규화 편향(추정/실제), Brier(목록 완전 확률, 실제는 모두 불완전이라 결과 0), 거짓 완료율
import pandas as pd, sys, hashlib
out = sys.argv[1]; files = dict(a.split("=", 1) for a in sys.argv[2:])
rows = []
for model, f in files.items():
    print("SHA-256", hashlib.sha256(open(f, "rb").read()).hexdigest(), f)
    d = pd.read_csv(f)
    for mem in ["full", "compact"]:
        x = d[(d.memory == mem) & (d.condition == "free")].dropna(subset=["est_missing"])
        incomplete = (x.true_missing > 0)
        p = x.prob_complete / 100.0
        rows.append(dict(model=model, memory=mem, n=len(x), true_missing=x.true_missing.mean(),
            est=x.est_missing.mean(), mae=(x.est_missing - x.true_missing).abs().mean(),
            bias=(x.est_missing - x.true_missing).mean(),
            ratio=(x.est_missing / x.true_missing).median(),
            p_complete=p.mean(), brier=((p - (~incomplete).astype(float)) ** 2).mean(),
            incomplete_n=int(incomplete.sum()), est_zero_n=int((x.est_missing == 0).sum()),
            p_ge50_n=int((p >= 0.5).sum())))
r = pd.DataFrame(rows); r.to_csv(out, index=False, encoding="utf-8-sig"); print(r.round(3).to_string())
