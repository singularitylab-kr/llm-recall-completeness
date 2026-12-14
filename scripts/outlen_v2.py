# 조건별 피험 호출 토큰(입력, 보이는 출력, 추론)과 비용, 종료 사유 (원고 부록 표 tab:tokens 출처)
import json, sys, collections, csv
out = sys.argv[1]; files = sys.argv[2:]
def tok(r):
    u = r.get("usage") or {}; m = r["model"]
    if m.startswith("claude"):
        inp = (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
        rs = (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
        return inp, (u.get("output_tokens") or 0) - rs, rs
    if m.startswith("gpt"):
        rs = (u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        return u.get("input_tokens") or 0, (u.get("output_tokens") or 0) - rs, rs
    return u.get("prompt_token_count") or 0, u.get("candidates_token_count") or 0, u.get("thoughts_token_count") or 0
spk = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0]); stops = collections.Counter(); seen = set()
for f in files:
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); t = r["tag"].split("/")
        if "judge" in t or r["model"].startswith(("claude-sonnet", "claude-haiku")): continue
        if len(t) < 4 or t[2] not in ("full", "compact") or t[-1] == "assess" or "#" in r["tag"] or t[3].startswith("free_r"): continue
        if (r["model"], r["tag"]) in seen: continue
        seen.add((r["model"], r["tag"]))
        fam = "claude" if "claude" in r["model"] else "gpt" if "gpt" in r["model"] else "gemini"
        a, b, c = tok(r); k = (fam, t[2], t[3], t[0], t[1])
        s = spk[k]; s[0] += a; s[1] += b; s[2] += c; s[3] += float(r.get("cost_usd") or 0); s[4] += 1
        stops[(fam, str(r.get("stop_reason")))] += 1
agg = collections.defaultdict(list)
for k, v in spk.items(): agg[k[:3]].append(v)
with open(out, "w", newline="", encoding="utf-8") as g:
    w = csv.writer(g); w.writerow(["model", "memory", "condition", "speakers", "calls_per_speaker", "input_tokens_per_speaker", "visible_output_tokens_per_speaker", "reasoning_tokens_per_speaker", "cost_usd_per_speaker"])
    for k in sorted(agg):
        v = agg[k]; n = len(v)
        w.writerow(list(k) + [n] + [round(sum(x[i] for x in v) / n, 1 if i == 4 else 0) if i != 3 else round(sum(x[3] for x in v) / n, 3) for i in (4, 0, 1, 2, 3)])
for k, n in sorted(stops.items()): print(k, n)
