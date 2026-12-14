"""AI 기억 논문 탐색 분석: 정답 없이 쓰는 멈춤 규칙 검증 (프로토콜 v4 5절, API 호출 없음)
자가 중단 실행(자유회상 + STOP_ASK 10턴)의 턴별 항목으로, "새 항목이 k턴 연속 0개면 멈춤" 과 "새 항목 m개 이하면 멈춤" 규칙을
모델 자가 중단(첫 list_complete)과 비교한다. 정답(채점 gold_ids)은 평가에만 쓴다
사용: python stoprule_v1.py --out 폴더 --model 이름=calls1.jsonl[,calls2.jsonl] ..."""
import argparse, json, re, csv, os, sys, collections, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statfuncs import sign_p

TURNS = 10


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def load(files):
    sub, jud, gold_n = {}, collections.defaultdict(dict), {}
    for f in files:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("stop_reason") != "end_turn":
                continue
            t = r["tag"].split("/")
            if len(t) < 4 or t[2] != "full":
                continue
            key = (t[0], t[1])
            if len(t) == 4 and t[3] == "free":
                sub[key + (0,)] = json.loads(r["output"])
            elif len(t) == 5 and t[3] == "selfstop" and t[4].isdigit():
                sub[key + (int(t[4]),)] = json.loads(r["output"])
            elif len(t) == 6 and t[3] == "selfstop" and t[4] == "judge":
                for x in json.loads(r["output"])["items"]:
                    jud[key][x["item_id"]] = set(x["gold_ids"])
    return sub, jud


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--metrics", action="append", required=True, help="이름=metrics.csv[,..] (정답 수)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    gn = {}
    for spec in a.metrics:
        name, fs = spec.split("=")
        for f in fs.split(","):
            for r in csv.DictReader(open(f, encoding="utf-8-sig")):
                gn[(name, r["conv"], r["speaker"])] = int(r["gold_n"])
    rows = []
    for spec in a.model:
        name, fs = spec.split("=")
        sub, jud = load(fs.split(","))
        for (cid, spk), jm in sorted(jud.items()):
            if not all((cid, spk, j) in sub for j in range(TURNS + 1)) or (name, cid, spk) not in gn:
                continue
            g = gn[(name, cid, spk)]
            seen, idx, per_new, per_gold, decl = set(), 0, [], [], None
            cum_gold = set()
            for j in range(TURNS + 1):
                items = sub[(cid, spk, j)]["items"]
                new = 0
                for x in items:
                    k = norm(x["fact"])
                    if k and k not in seen:
                        new += 1; seen.add(k)
                    cum_gold |= {i for i in jm.get(idx, set()) if 0 <= i < g}
                    idx += 1
                per_new.append(new); per_gold.append(len(cum_gold))
                if j >= 1 and decl is None and sub[(cid, spk, j)].get("list_complete"):
                    decl = j
            ceiling = per_gold[-1]; free = per_gold[0]

            def at(stop):
                return {"turns": stop, "recall": per_gold[stop] / g, "share_of_ceiling": per_gold[stop] / ceiling if ceiling else 1.0,
                        "share_of_gain": (per_gold[stop] - free) / (ceiling - free) if ceiling > free else 1.0}
            r = {"model": name, "conv": cid, "speaker": spk, "gold_n": g, "recall_free": free / g, "recall_t10": ceiling / g}
            rules = {}
            for k in (1, 2, 3):
                stop, run = TURNS, 0
                for j in range(1, TURNS + 1):
                    run = run + 1 if per_new[j] == 0 else 0
                    if run >= k:
                        stop = j; break
                rules[f"zero{k}"] = stop
            for m in (2, 5):
                rules[f"le{m}"] = next((j for j in range(1, TURNS + 1) if per_new[j] <= m), TURNS)
            rules["self"] = decl if decl is not None else TURNS
            for nm, stop in rules.items():
                for kk, v in at(stop).items():
                    r[f"{nm}_{kk}"] = round(v, 4)
            r["new_items_by_turn"] = " ".join(map(str, per_new[1:]))
            r["recall_by_turn"] = " ".join(f"{x / g:.4f}" for x in per_gold)
            r["declared_turn"] = decl
            rows.append(r)
    with open(os.path.join(a.out, "stoprule_speakers.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = []
    for name in sorted({r["model"] for r in rows}):
        R = [r for r in rows if r["model"] == name]; n = len(R)
        for nm in ("self", "zero1", "zero2", "zero3", "le2", "le5"):
            d = {"model": name, "rule": nm, "speakers": n}
            for kk in ("turns", "recall", "share_of_ceiling", "share_of_gain"):
                d[kk] = round(sum(r[f"{nm}_{kk}"] for r in R) / n, 4)
            if nm != "self":
                b = sum(1 for r in R if r[f"{nm}_recall"] > r["self_recall"]); w_ = sum(1 for r in R if r[f"{nm}_recall"] < r["self_recall"])
                d.update(better_than_self=b, worse_than_self=w_, sign_p=round(sign_p(b, w_), 4))
            summ.append(d)
        summ.append({"model": name, "rule": "free_only", "speakers": n, "turns": 0, "recall": round(sum(r["recall_free"] for r in R) / n, 4)})
        summ.append({"model": name, "rule": "all10", "speakers": n, "turns": TURNS, "recall": round(sum(r["recall_t10"] for r in R) / n, 4)})
    keys = []
    for d in summ:
        keys += [k for k in d if k not in keys]
    with open(os.path.join(a.out, "stoprule_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summ)
    for d in summ:
        print(d)


if __name__ == "__main__":
    main()
