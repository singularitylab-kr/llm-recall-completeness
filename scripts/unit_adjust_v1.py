"""Convert each separate omission estimate (free recall) to gold-fact units (Section 4.2, Appendix H).
No API calls. Usage: python unit_adjust_v1.py results/metrics results/analysis/unit_adjust.csv
g1 = items matching gold / distinct gold facts matched; g2 = all items / distinct gold facts matched.
adj = est_missing / g. Reported means are over 20 speakers."""
import sys, pandas as pd
M, out = sys.argv[1], sys.argv[2]
F = {"Claude": f"{M}/claude_main_v3.csv", "GPT": f"{M}/gpt_main.csv", "Gemini": f"{M}/gemini_main.csv"}
rows = []
for m, f in F.items():
    d = pd.read_csv(f, encoding="utf-8-sig")
    for mem in ["full", "compact"]:
        x = d[(d.memory == mem) & (d.condition == "free")].drop_duplicates(["conv", "speaker"]).copy()
        x["g1"] = x.matches_gold_n / x.gold_unique_matched; x["g2"] = x.items_n / x.gold_unique_matched
        x["adj1"] = x.est_missing / x.g1; x["adj2"] = x.est_missing / x.g2
        rows.append(dict(model=m, memory=mem, n=len(x), items=x.items_n.mean(), g1=x.g1.mean(), g2=x.g2.mean(),
                         est=x.est_missing.mean(), adj1=x.adj1.mean(), adj2=x.adj2.mean(), true=x.true_missing.mean(),
                         over_raw=int((x.est_missing > x.true_missing).sum()), over_adj1=int((x.adj1 > x.true_missing).sum()),
                         over_adj2=int((x.adj2 > x.true_missing).sum())))
r = pd.DataFrame(rows); r.to_csv(out, index=False); print(r.round(2).to_string())
