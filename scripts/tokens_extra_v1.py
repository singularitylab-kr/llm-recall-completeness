# 원고 v11 표 14 추가 행: GPT·Gemini 월별 단서(assess 호출 제외)와 긴 한 번 요청(세 모델, 10명). 계산 방식은 outlen_v2.py와 같음 (API 호출 없음)
# 사용: python tokens_extra_v1.py OUT.csv PAPER_AI_MEMORY_DIR
import json, glob, collections, csv, sys, os
out, P = sys.argv[1], sys.argv[2]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outlen_v2.py"), encoding="utf-8").read()
exec(src[src.index("def tok"):src.index("spk = ")])
def agg(files, cond):
    spk = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0]); seen = set()
    for f in files:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); t = r["tag"].split("/")
            if "judge" in t or r["model"].startswith(("claude-sonnet", "claude-haiku")) or len(t) < 4 or t[2] != "full" or t[3] != cond or t[-1] == "assess" or "#" in r["tag"]: continue
            if (r["model"], r["tag"]) in seen: continue
            seen.add((r["model"], r["tag"]))
            fam = "claude" if "claude" in r["model"] else "gpt" if "gpt" in r["model"] else "gemini"
            a, b, c = tok(r); s = spk[(fam, t[0], t[1])]; s[0] += a; s[1] += b; s[2] += c; s[3] += float(r.get("cost_usd") or 0); s[4] += 1
    by = collections.defaultdict(list)
    for k, v in spk.items(): by[k[0]].append(v)
    return {fam: (len(v), [round(sum(x[i] for x in v) / len(v), 1 if i == 4 else 0) if i != 3 else round(sum(x[3] for x in v) / len(v), 3) for i in (4, 0, 1, 2, 3)]) for fam, v in by.items()}
rows = []
for fam, (n, v) in sorted(agg(glob.glob(f"{P}/gpt_cued/*/calls.jsonl") + glob.glob(f"{P}/gemini_cued/*/calls.jsonl"), "cued").items()): rows.append([fam, "full", "cued", n] + v)
for fam, (n, v) in sorted(agg(glob.glob(f"{P}/ablation/*/*/calls.jsonl"), "onecall").items()): rows.append([fam, "full", "onecall", n] + v)
with open(out, "w", newline="", encoding="utf-8") as g:
    w = csv.writer(g); w.writerow(["model", "memory", "condition", "speakers", "calls_per_speaker", "input_tokens_per_speaker", "visible_output_tokens_per_speaker", "reasoning_tokens_per_speaker", "cost_usd_per_speaker"]); w.writerows(rows)
for r in rows: print(r)
