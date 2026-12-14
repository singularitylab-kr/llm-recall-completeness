"""AI 기억 논문 세 모델 비교 분석 v1 (API 호출 없음), 비교 프로토콜 v2의 6절과 9절을 구현
입력: --model 이름=metrics.csv들(쉼표):calls.jsonl들(쉼표) 를 모델마다 하나씩. 출력 폴더에 표 csv
- H1 전체 문맥 자유회상 과소추정(true_missing - est_missing > 0)
- H2 전체 문맥 반복 질문 재현율 - 자유회상 재현율 > 0
- H3 자가 중단에서 처음 "다 적었다"고 한 시점의 실제 남은 수 - 추정 > 0
- H4 그 시점 뒤 재질문으로 더 나온 정답 수 > 0
- H5 압축 뒤 반복 질문 재현율 - 자유회상 재현율의 95% 군집 신뢰구간이 ±0.03 안이면 "차이 없음", 아니면 "판정 보류"
- 검정: 화자 정확 부호검정과 Wilcoxon, 대화 단위 부호검정, 대화 군집 부트스트랩(10,000회, seed 20261214). H1~H4는 모델마다 Holm(대화 단위 p)
- 민감도: conv-26 제외(GPT, Gemini), 첫 자유회상이 재시도된 화자 제외
- 모델 간: 핵심 지표 5개(H5 대신 요약 보존율은 별도 입력이 있을 때) 모델 쌍 화자 짝 차이, Holm 15개
- 기타: 반복 실행 변동(자유회상 3회의 화자별 표준편차 평균), 무문맥 재현율, 정밀도와 근거 없음 비율, 비정상 종료 비율"""
import sys, os, json, csv, argparse
from collections import defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statfuncs import sign_p, wilcoxon_p, boot_ci

T = 10


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); m = len(ps); run = 0
    for r, i in enumerate(idx):
        run = max(run, min(1, (m - r) * ps[i])); out[i] = run
    return out


def load_model(spec):
    mfiles, cfiles = spec.split(":")
    rows = [r for f in mfiles.split(",") for r in csv.DictReader(open(f, encoding="utf-8-sig"))]
    m = pd.DataFrame(rows)
    for c in ["gold_n", "items_n", "gold_unique_matched", "matches_gold_n", "supported_not_in_gold_n", "unsupported_n", "true_missing"]:
        m[c] = pd.to_numeric(m[c])
    m["recall"] = pd.to_numeric(m["recall"]); m["est_missing"] = pd.to_numeric(m["est_missing"], errors="coerce")
    m = m.drop_duplicates(["conv", "speaker", "memory", "condition"], keep="last")
    recs = [json.loads(l) for f in cfiles.split(",") for l in open(f, encoding="utf-8")]
    return m, recs


def selfstop(m, recs):
    """화자별 자가 중단 지표. 성공 응답(stop_reason end_turn)만 사용, 같은 태그는 마지막 성공 응답"""
    G = {(r.conv, r.speaker): int(r.gold_n) for r in m.itertuples()}
    turn = defaultdict(dict); judge = defaultdict(dict)
    for r in recs:
        if r.get("stop_reason", "end_turn") != "end_turn": continue
        t = r["tag"].split("/")
        if len(t) < 4 or t[2] != "full": continue
        k = (t[0], t[1]); o = json.loads(r["output"])
        if t[3] == "free" and len(t) == 4: turn[k][0] = o
        elif t[3] == "selfstop" and len(t) == 5: turn[k][int(t[4])] = o
        elif t[3] == "selfstop" and t[4] == "judge": judge[k][int(t[5])] = o
    out = []
    for k in sorted(turn):
        if len(turn[k]) < T + 1 or k not in G: continue
        g = G[k]; sizes = [len(turn[k][j]["items"]) for j in range(T + 1)]; b = np.cumsum(sizes)
        ig = defaultdict(set)
        for jr in judge[k].values():
            for x in jr["items"]: ig[x["item_id"]].update(i for i in x["gold_ids"] if 0 <= i < g)
        cum = []; seen = set(); first = None
        for j in range(T + 1):
            lo = 0 if j == 0 else b[j - 1]
            for i in range(lo, b[j]): seen |= ig.get(i, set())
            cum.append(len(seen))
            if j > 0 and turn[k][j].get("list_complete") and first is None: first = j
        stop = first if first is not None else T
        out.append(dict(conv=k[0], speaker=k[1], gold_n=g, stop_turn=stop, said_complete=first is not None,
                        est_at_stop=turn[k][stop].get("estimated_missing", 0) if stop > 0 else np.nan,
                        true_missing_at_stop=g - cum[stop], gold_after_stop=cum[T] - cum[stop],
                        recall_at_stop=cum[stop] / g, recall_10=cum[T] / g))
    d = pd.DataFrame(out)
    if len(d): d["under_at_stop"] = d.true_missing_at_stop - d.est_at_stop
    return d


def per_speaker(m, recs):
    def cell(mem, cond):
        return m[(m.memory == mem) & (m.condition == cond)].set_index(["conv", "speaker"])
    ff, fm, cf, cm = cell("full", "free"), cell("full", "more"), cell("compact", "free"), cell("compact", "more")
    s = pd.DataFrame(index=ff.index)
    s["free_recall"] = ff.recall; s["free_under"] = ff.true_missing - ff.est_missing
    s["free_est"] = ff.est_missing; s["free_true_missing"] = ff.true_missing
    s["more_gain"] = fm.recall - ff.recall
    s["compact_more_minus_free"] = cm.recall - cf.recall
    ss = selfstop(m, recs).set_index(["conv", "speaker"]) if len(recs) else pd.DataFrame()
    for c in ["stop_turn", "est_at_stop", "true_missing_at_stop", "under_at_stop", "gold_after_stop", "recall_at_stop", "recall_10"]:
        if c in ss: s["ss_" + c] = ss[c]
    reps = [cell("full", c).recall for c in ("free", "free_r1", "free_r2") if len(cell("full", c))]
    if len(reps) == 3:
        R = pd.concat(reps, axis=1); s["rep_recall_sd"] = R.std(axis=1, ddof=1)
        E = pd.concat([cell("full", c).est_missing for c in ("free", "free_r1", "free_r2")], axis=1); s["rep_est_sd"] = E.std(axis=1, ddof=1)
    nc = cell("none", "nocontext")
    if len(nc): s["nocontext_recall"] = nc.recall
    s["free_precision"] = (ff.matches_gold_n + ff.supported_not_in_gold_n) / (ff.matches_gold_n + ff.supported_not_in_gold_n + ff.unsupported_n)
    s["free_unsupported_rate"] = ff.unsupported_n / (ff.matches_gold_n + ff.supported_not_in_gold_n + ff.unsupported_n)
    s["free_items"] = ff.items_n
    return s.reset_index()


def test(d, col, alt="greater"):
    x = d[["conv", col]].dropna()
    w, l = int((x[col] > 0).sum()), int((x[col] < 0).sum())
    dl = x.groupby("conv")[col].mean(); dw, dlo = int((dl > 0).sum()), int((dl < 0).sum())
    ci = boot_ci(x, col)
    return dict(mean=x[col].mean(), ci_lo=ci[0], ci_hi=ci[1], n=len(x), pos=w, neg=l, p_sign=sign_p(w, l),
                p_wilcoxon=wilcoxon_p(x[col].values), dlg_pos=dw, dlg_neg=dlo, p_dlg=sign_p(dw, dlo))


def hyp(s, label):
    rows = []
    for h, col in [("H1", "free_under"), ("H2", "more_gain"), ("H3", "ss_under_at_stop"), ("H4", "ss_gold_after_stop")]:
        if col in s and s[col].notna().any(): rows.append(dict(set=label, hyp=h, metric=col, **test(s, col)))
    if rows:
        adj = holm([r["p_dlg"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_dlg_holm"] = a
            r["verdict"] = ("replicated" if (r["mean"] > 0 and a < 0.05) else "partial" if r["mean"] > 0 else "not replicated")
    if "compact_more_minus_free" in s and s.compact_more_minus_free.notna().any():
        t = test(s, "compact_more_minus_free")
        t["verdict"] = "no difference (within +-0.03)" if (t["ci_lo"] > -0.03 and t["ci_hi"] < 0.03) else "undetermined"
        rows.append(dict(set=label, hyp="H5", metric="compact_more_minus_free", **t))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--retention", action="append", default=[], help="이름=요약보존 csv(화자별 present_share, partial_share)")
    ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S, H, Q = {}, [], []
    for spec in a.model:
        name, rest = spec.split("=", 1); m, recs = load_model(rest); s = per_speaker(m, recs); s.insert(0, "model", name); S[name] = s
        H += hyp(s, f"{name}: all")
        if name != "claude": H += hyp(s[s.conv != "conv-26"], f"{name}: excl conv-26")
        retried = {tuple(r["tag"].split("/")[:2]) for r in recs if r.get("stop_reason") == "empty_first_free" and r["tag"].split("/")[2] == "full"}
        if retried: H += hyp(s[[(c, p) not in retried for c, p in zip(s.conv, s.speaker)]], f"{name}: excl retried first free ({len(retried)})")
        subj = [r for r in recs if "/judge/" not in r["tag"] and not r["model"].startswith("claude-sonnet")]
        stops = pd.Series([r.get("raw_stop", r.get("stop_reason")) for r in subj]).value_counts().to_dict()
        att = pd.Series([r.get("stop_reason") for r in subj]).value_counts().to_dict()
        Q.append(dict(model=name, subject_records=len(subj), raw_stop=json.dumps(stops), final_status=json.dumps(att),
                      rep_recall_sd=s.get("rep_recall_sd", pd.Series(dtype=float)).mean(),
                      rep_est_sd=s.get("rep_est_sd", pd.Series(dtype=float)).mean(),
                      nocontext_recall=s.get("nocontext_recall", pd.Series(dtype=float)).mean(),
                      free_precision=s.free_precision.mean(), free_unsupported_rate=s.free_unsupported_rate.mean(),
                      free_items=s.free_items.mean()))
    for spec in a.retention:
        name, f = spec.split("="); r = pd.read_csv(f, encoding="utf-8-sig")
        r["retained"] = r.present_share + r.partial_share
        S[name] = S[name].merge(r[["conv", "speaker", "retained"]], on=["conv", "speaker"], how="left")
    allS = pd.concat(S.values()); allS.to_csv(f"{a.out}/per_speaker.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(H).to_csv(f"{a.out}/hypotheses.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(Q).to_csv(f"{a.out}/quality.csv", index=False, encoding="utf-8-sig")
    names = list(S); metrics = ["free_recall", "free_under", "more_gain", "ss_under_at_stop", "retained"]
    P = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            x = S[names[i]].merge(S[names[j]], on=["conv", "speaker"], suffixes=("_a", "_b"))
            for mt in metrics:
                if f"{mt}_a" not in x or f"{mt}_b" not in x: continue
                x["d"] = x[f"{mt}_a"] - x[f"{mt}_b"]
                if x.d.notna().sum() < 5: continue
                P.append(dict(a=names[i], b=names[j], metric=mt, mean_a=x[f"{mt}_a"].mean(), mean_b=x[f"{mt}_b"].mean(), **test(x, "d")))
    if P:
        adj = holm([p["p_dlg"] for p in P])
        for p, q in zip(P, adj): p["p_dlg_holm"] = q
    pd.DataFrame(P).to_csv(f"{a.out}/pairwise.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(H)[["set", "hyp", "mean", "ci_lo", "ci_hi", "pos", "neg", "p_dlg", "p_dlg_holm", "verdict"]].round(4).to_string())
    print(pd.DataFrame(Q).to_string())
    if P: print(pd.DataFrame(P)[["a", "b", "metric", "mean_a", "mean_b", "mean", "ci_lo", "ci_hi", "p_dlg", "p_dlg_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
