"""Month-cued recall vs free recall and asked-again, per model (paper Section 4.3).
Usage: python month_cued_analysis_v1.py OUT.csv model=CUED_METRICS[,..]=MORE_METRICS ...
CUED_METRICS hold memory=full rows for conditions free and cued; MORE_METRICS hold condition more.
Speaker-level and dialogue-level two-sided sign tests; 95% cluster bootstrap over dialogues (10,000, seed 20261214)."""
import sys, math, hashlib
import numpy as np, pandas as pd

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
def sign(x):
    x = [v for v in x if abs(v) > 1e-9]; n = len(x); k = sum(v > 0 for v in x)
    return k, n, min(1.0, sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n * 2)
def boot(p, col):
    rng = np.random.default_rng(20261214); convs = p.conv.unique(); g = {c: p[p.conv == c][col].values for c in convs}
    out = [np.concatenate([g[c] for c in rng.choice(convs, len(convs))]).mean() for _ in range(10000)]
    return np.percentile(out, [2.5, 97.5])

rows = []
for arg in sys.argv[2:]:
    m, rest = arg.split("=", 1); cued, more = rest.split("=")
    files = cued.split(",")
    for f in files + [more]: print(m, f, sha(f))
    c = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files]); c = c[c.memory == "full"]
    mo = pd.read_csv(more, encoding="utf-8-sig"); mo = mo[(mo.memory == "full") & (mo.condition == "more")]
    p = c[c.condition.isin(["free", "cued"])].pivot_table(index=["conv", "speaker"], columns="condition", values="recall").reset_index()
    p = p.merge(mo[["conv", "speaker", "recall"]].rename(columns={"recall": "more"}), on=["conv", "speaker"])
    p["d_free"] = p.cued - p.free; p["d_more"] = p.cued - p.more
    r = {"model": m, "n": len(p), "free": p.free.mean(), "more": p.more.mean(), "cued": p.cued.mean()}
    for k in ["d_free", "d_more"]:
        lo, hi = boot(p, k); ks, ns, ps = sign(p[k]); kc, nc, pc = sign(p.groupby("conv")[k].mean())
        r.update({k: p[k].mean(), k + "_ci_lo": lo, k + "_ci_hi": hi, k + "_spk_higher": ks, k + "_spk_nonzero": ns,
                  k + "_spk_p": ps, k + "_conv_higher": kc, k + "_conv_nonzero": nc, k + "_conv_p": pc})
    rows.append(r)
out = pd.DataFrame(rows).round(4); out.to_csv(sys.argv[1], index=False); print(out.T)
