"""AI 기억 논문 탐색 분석: 독립 반복 자유회상 3회의 겹침으로 남은 정답 사실 수 추정 (프로토콜 v4 4절, API 호출 없음)
- 종 = 정답 사실, 표본 = 독립 실행(free, free_r1, free_r2). 채점자가 붙인 gold_ids 로 같은 사실을 식별(식별이 맞을 때의 상한)
- 추정기: Chao2 편향 보정형 S = S_obs + (T-1)/T * Q1(Q1-1)/(2(Q2+1)), 1차 jackknife S = S_obs + Q1 (T-1)/T
- 95% 구간: Chao(1987) 로그 변환 구간(편향 보정형 분산 근사)
- 비교: 실제 남은 수(정답 수 - 세 번 합쳐 나온 정답 수), 모델 자기 추정(첫 자유회상 직후 est_missing)
사용: python recapture_v1.py --out 폴더 --model 이름=calls.jsonl[,calls2.jsonl]=metrics.csv[,metrics2.csv] ..."""
import argparse, json, csv, math, random, collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statfuncs import sign_p

T = 3
CONDS = ("free", "free_r1", "free_r2")


def chao2(qs, sobs):
    q1, q2 = qs.get(1, 0), qs.get(2, 0)
    f0 = (T - 1) / T * q1 * (q1 - 1) / (2 * (q2 + 1))
    s = sobs + f0
    # 분산 근사(Chao 1987 형식, 편향 보정형) 와 로그 변환 구간
    k = (T - 1) / T
    var = (k * q1 * (q1 - 1) / (2 * (q2 + 1)) + k ** 2 * q1 * (2 * q1 - 1) ** 2 / (4 * (q2 + 1) ** 2)
           + k ** 2 * q1 ** 2 * q2 * (q1 - 1) ** 2 / (4 * (q2 + 1) ** 4))
    if f0 <= 0 or var <= 0:
        return s, f0, sobs, sobs + (q1 if q1 else 0)
    c = math.exp(1.96 * math.sqrt(math.log(1 + var / f0 ** 2)))
    return s, f0, sobs + f0 / c, sobs + f0 * c


def load_calls(files):
    m = collections.defaultdict(set)
    for f in files:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("stop_reason") != "end_turn":
                continue
            t = r["tag"].split("/")
            if len(t) >= 6 and t[2] == "full" and t[3] in CONDS and t[4] == "judge":
                for x in json.loads(r["output"])["items"]:
                    m[(t[0], t[1], t[3])].update(x["gold_ids"])
    return m


def load_metrics(files):
    g, est = {}, {}
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            if r["memory"] == "full" and r["condition"] == "free":
                g[(r["conv"], r["speaker"])] = int(r["gold_n"])
                est[(r["conv"], r["speaker"])] = float(r["est_missing"]) if r["est_missing"] not in ("", "None") else None
    return g, est


def boot(rows, key, n=10000, seed=20261214):
    convs = sorted({r["conv"] for r in rows}); rng = random.Random(seed); by = collections.defaultdict(list)
    for r in rows:
        by[r["conv"]].append(r[key])
    vals = []
    for _ in range(n):
        v = [x for c in (rng.choice(convs) for _ in convs) for x in by[c]]
        vals.append(sum(v) / len(v))
    vals.sort(); return vals[int(0.025 * n)], vals[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--model", action="append", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    allrows, summ = [], []
    for spec in a.model:
        name, cf, mf = spec.split("=")
        m = load_calls(cf.split(",")); g, est = load_metrics(mf.split(","))
        rows = []
        for (cid, spk), gn in sorted(g.items()):
            sets = [m.get((cid, spk, c)) for c in CONDS]
            if any(s is None for s in sets):
                continue
            inc = collections.Counter(i for s in sets for i in s if 0 <= i < gn)
            qs = collections.Counter(inc.values()); sobs = len(inc)
            s, f0, lo, hi = chao2(qs, sobs)
            jk = sobs + qs.get(1, 0) * (T - 1) / T
            true_rem = gn - sobs
            r = {"model": name, "conv": cid, "speaker": spk, "gold_n": gn, "s_obs": sobs, "q1": qs.get(1, 0), "q2": qs.get(2, 0),
                 "q3": qs.get(3, 0), "chao2_unseen": round(f0, 2), "chao2_lo": round(lo - sobs, 2), "chao2_hi": round(hi - sobs, 2),
                 "jack1_unseen": round(jk - sobs, 2), "true_unseen": true_rem,
                 "covered": int(lo - sobs <= true_rem <= hi - sobs),
                 "chao2_err": round(f0 - true_rem, 2), "jack1_err": round(jk - sobs - true_rem, 2),
                 # 자기 추정은 첫 실행 하나 기준이라 비교 대상도 첫 실행 뒤 실제 남은 수
                 "free1_true_missing": gn - len({i for i in sets[0] if 0 <= i < gn}),
                 "self_est": est.get((cid, spk))}
            r["self_err"] = None if r["self_est"] is None else round(r["self_est"] - r["free1_true_missing"], 2)
            # 첫 실행 하나만 보고 남은 수를 맞히는 문제로 맞춘 Chao2: (Chao2 총수 - 첫 실행 회상 수)
            r["chao2_free1_unseen"] = round(s - len({i for i in sets[0] if 0 <= i < gn}), 2)
            r["chao2_free1_err"] = round(r["chao2_free1_unseen"] - r["free1_true_missing"], 2)
            rows.append(r)
        allrows += rows
        if not rows:
            continue
        n = len(rows)
        def mae(k):
            v = [abs(r[k]) for r in rows if r[k] is not None]; return round(sum(v) / len(v), 2)
        def bias(k):
            v = [r[k] for r in rows if r[k] is not None]; return round(sum(v) / len(v), 2)
        for r in rows:
            r["abs_chao2_free1_err"] = abs(r["chao2_free1_err"]); r["abs_self_err"] = abs(r["self_err"]) if r["self_err"] is not None else None
        pairs = [(r["abs_chao2_free1_err"], r["abs_self_err"]) for r in rows if r["abs_self_err"] is not None]
        better = sum(1 for x, y in pairs if x < y); worse = sum(1 for x, y in pairs if x > y)
        summ.append({"model": name, "speakers": n, "true_unseen_mean": round(sum(r["true_unseen"] for r in rows) / n, 2),
                     "chao2_unseen_mean": round(sum(r["chao2_unseen"] for r in rows) / n, 2),
                     "chao2_mae": mae("chao2_err"), "chao2_bias": bias("chao2_err"), "jack1_mae": mae("jack1_err"), "jack1_bias": bias("jack1_err"),
                     "chao2_ci_coverage": round(sum(r["covered"] for r in rows) / n, 3),
                     "free1_true_missing_mean": round(sum(r["free1_true_missing"] for r in rows) / n, 2),
                     "chao2_free1_mae": mae("chao2_free1_err"), "chao2_free1_bias": bias("chao2_free1_err"),
                     "self_mae": mae("self_err"), "self_bias": bias("self_err"),
                     "chao2_better_than_self": better, "chao2_worse_than_self": worse, "sign_p": round(sign_p(better, worse), 4),
                     "abs_err_diff_ci": boot([dict(conv=r["conv"], d=r["abs_chao2_free1_err"] - r["abs_self_err"]) for r in rows if r["abs_self_err"] is not None], "d")})
    with open(os.path.join(a.out, "recapture_speakers.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    with open(os.path.join(a.out, "recapture_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    for s in summ:
        print(s)


if __name__ == "__main__":
    main()
