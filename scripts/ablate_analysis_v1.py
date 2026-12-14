"""문구 소거 실험 분석 v1 (프로토콜 v3 1절, API 호출 없음)
입력: --model 이름=ablation.csv들(쉼표). 출력: 화면 요약과 --out 폴더의 effects.csv, cells.csv"""
import sys, os, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statfuncs import sign_p, boot_ci


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); m = len(ps); run = 0
    for r, i in enumerate(idx):
        run = max(run, min(1, (m - r) * ps[i])); out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", action="append", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); E, CELL = [], []
    for spec in a.model:
        name, fs = spec.split("=", 1)
        d = pd.concat(pd.read_csv(f, encoding="utf-8-sig") for f in fs.split(","))
        d = d.drop_duplicates(["conv", "speaker", "cell"], keep="last")
        fac = d[d.cell.str.match(r"E\dL\dJ\d")].copy()
        for k, p in (("E", 1), ("L", 3), ("J", 5)):
            fac[k] = fac.cell.str[p].astype(int)
        full = fac.groupby(["conv", "speaker"]).cell.nunique()
        keep = full[full == 8].index
        fac = fac.set_index(["conv", "speaker"]).loc[keep].reset_index()
        print(f"{name}: 8칸이 모두 있는 화자 {len(keep)}명")
        rows = []
        for k in ("E", "L", "J"):
            w = fac.groupby(["conv", "speaker", k]).recall_final.mean().unstack(k)
            x = (w[1] - w[0]).rename("d").reset_index()
            pos, neg = int((x.d > 0).sum()), int((x.d < 0).sum())
            ci = boot_ci(x, "d")
            rows.append(dict(model=name, factor=k, effect=x.d.mean(), ci_lo=ci[0], ci_hi=ci[1], pos=pos, neg=neg, p_sign=sign_p(pos, neg), n=len(x)))
        for r, h in zip(rows, holm([r["p_sign"] for r in rows])):
            r["p_holm"] = h
        E += rows
        c = d.groupby("cell").agg(n=("recall_final", "size"), recall=("recall_final", "mean"),
                                  declared_turn=("declared_turn", "mean"), declared_n=("declared_turn", lambda s: s.notna().sum()),
                                  est_at_decl=("est_at_decl", "mean"), true_missing_at_decl=("true_missing_at_decl", "mean"),
                                  new_gold_after_decl=("new_gold_after_decl", "mean"), first_empty=("first_empty_turn", "mean"),
                                  unsupported=("unsupported_n", "mean")).reset_index()
        c.insert(0, "model", name); CELL.append(c)
    pd.set_option("display.width", 250)
    e = pd.DataFrame(E); e.to_csv(f"{a.out}/effects.csv", index=False, encoding="utf-8-sig"); print(e.round(4).to_string())
    c = pd.concat(CELL); c.to_csv(f"{a.out}/cells.csv", index=False, encoding="utf-8-sig"); print(c.round(3).to_string())


if __name__ == "__main__":
    main()
