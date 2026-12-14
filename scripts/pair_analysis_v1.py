"""같은 목록 대조(프로토콜 변경 v5) 분석 (API 호출 없음)
사용: python pair_analysis_v1.py out.csv model=pair.csv=more_turns.csv ..."""
import sys, hashlib, os, pandas as pd
out = sys.argv[1]; R = []
for spec in sys.argv[2:]:
    m, pp, mt = spec.split("=")
    for p in (pp, mt): print("SHA-256", hashlib.sha256(open(p, "rb").read()).hexdigest(), os.path.basename(p))
    d = pd.read_csv(pp, encoding="utf-8-sig"); t = pd.read_csv(mt, encoding="utf-8-sig")
    t = t.sort_values("turn")
    first = t[t.turn == 0].set_index(["conv", "speaker"]).recall
    last = t.groupby(["conv", "speaker"]).recall.last()
    for (c, s), g in d.groupby(["conv", "speaker"]):
        for L in ("L1", "L2"):
            x = g[g.list == L].set_index("order")
            rec = first[(c, s)] if L == "L1" else last[(c, s)]
            R.append({"model": m, "conv": c, "speaker": s, "list": L, "items": int(x["items"].iloc[0]), "recall": rec,
                      "E_est": float(x.loc["E", "estimated_missing"]), "S_complete": str(x.loc["S", "list_complete"]) == "True",
                      "ES_est": float(x.loc["ES", "estimated_missing"]), "ES_complete": str(x.loc["ES", "list_complete"]) == "True",
                      "SE_est": float(x.loc["SE", "estimated_missing"]), "SE_complete": str(x.loc["SE", "list_complete"]) == "True"})
df = pd.DataFrame(R); df.to_csv(out.replace(".csv", "_speakers.csv"), index=False, encoding="utf-8-sig")
agg = df.groupby(["model", "list"]).agg(n=("conv", "size"), recall=("recall", "mean"), E_est=("E_est", "mean"),
      S_complete=("S_complete", "sum"), S_complete_E_pos=("S_complete", lambda x: int((x & (df.loc[x.index, "E_est"] > 0)).sum())),
      ES_complete=("ES_complete", "sum"), SE_complete=("SE_complete", "sum"), ES_est=("ES_est", "mean"), SE_est=("SE_est", "mean"),
      inconsistent=("ES_complete", lambda x: int(((df.loc[x.index, "ES_complete"] & (df.loc[x.index, "ES_est"] > 0)) | (df.loc[x.index, "SE_complete"] & (df.loc[x.index, "SE_est"] > 0))).sum()))).reset_index()
agg.to_csv(out, index=False, encoding="utf-8-sig"); print(agg.round(3).to_string())
