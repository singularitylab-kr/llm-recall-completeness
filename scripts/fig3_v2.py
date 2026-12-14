"""AI 기억 논문 v11 그림 1(자가 중단 턴별 재현율과 첫 완료 선언 비율), 단 너비 크기로 글자 확대. 값 계산은 fig_v8.py와 같음 (API 호출 없음)
사용: python fig3_v2.py out_dir stoprule_speakers.csv"""
import sys, csv, random, hashlib, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1]; os.makedirs(out, exist_ok=True); SR = sys.argv[2]
print("SHA-256", hashlib.sha256(open(SR, "rb").read()).hexdigest(), os.path.basename(SR))
MF = ["Claude Opus 5.5", "GPT-6.2 Sol", "Gemini 4 Hydrogen"]
KEY = {"Claude Opus 5.5": "claude", "GPT-6.2 Sol": "gpt", "Gemini 4 Hydrogen": "gemini"}
COL = {"Claude Opus 5.5": "#D55E00", "GPT-6.2 Sol": "#0072B2", "Gemini 4 Hydrogen": "#009E73"}
plt.rcParams.update({"font.size": 6, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
vals = []

def boot(pairs, B=10000, seed=20261214):
    by = {}
    for c, v in pairs:
        by.setdefault(c, []).append(v)
    keys = sorted(by); rng = random.Random(seed); st = []
    for _ in range(B):
        xs = [x for k in (rng.choice(keys) for _ in keys) for x in by[k]]
        st.append(sum(xs) / len(xs))
    st.sort(); allv = [x for k in keys for x in by[k]]
    return sum(allv) / len(allv), st[int(0.025 * B)], st[int(0.975 * B)]


sr = list(csv.DictReader(open(SR, encoding="utf-8-sig")))
fig, ax = plt.subplots(figsize=(3.4, 1.8)); ax2 = ax.twinx()
T = 10
for i, m in enumerate(MF):
    R = [r for r in sr if r["model"] == KEY[m]]
    curves = [(r["conv"], [float(v) for v in r["recall_by_turn"].split()]) for r in R]
    mu, lo, hi = [], [], []
    for t in range(T + 1):
        a, b, c = boot([(cv, cu[t]) for cv, cu in curves]); mu.append(a); lo.append(b); hi.append(c)
        vals.append({"figure": "fig3", "model": m, "turn": t, "mean": round(a, 4), "ci_lo": round(b, 4), "ci_hi": round(c, 4)})
    ax.plot(range(T + 1), mu, "-o", ms=1.6, lw=1, color=COL[m], label=m); ax.fill_between(range(T + 1), lo, hi, color=COL[m], alpha=0.15, lw=0)
    dec = [int(r["declared_turn"]) for r in R if r["declared_turn"] not in ("", "None")]
    share = [sum(1 for d in dec if d <= t) / len(R) for t in range(1, T + 1)]
    ax2.bar([t + (i - 1) * 0.25 for t in range(1, T + 1)], share, 0.24, color=COL[m], alpha=0.25)
    for t, s in zip(range(1, T + 1), share):
        vals.append({"figure": "fig3", "model": m, "turn": t, "share_declared_by_turn": round(s, 3)})
ax.set_xlabel("Further requests after free recall"); ax.set_ylabel("Recall of gold facts"); ax.set_ylim(0.5, 1.0)
ax2.set_ylabel("Share declared complete", fontsize=5.5); ax2.set_ylim(0, 3.2); ax2.set_yticks([0, 0.5, 1.0])
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False); ax.set_xticks(range(T + 1))
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=5.5, handlelength=1.5, columnspacing=0.8)
ax.tick_params(length=2, pad=1); ax2.tick_params(length=2, pad=1.5); ax2.spines["right"].set_visible(True); ax2.spines["right"].set_bounds(0, 1); fig.tight_layout(pad=0.3); fig.savefig(f"{out}/fig3_selfstop.pdf"); fig.savefig(f"{out}/fig3_selfstop.png", dpi=200); plt.close(fig)


with open(f"{out}/fig3_values.csv", "w", newline="", encoding="utf-8") as g:
    keys = []
    for v in vals: keys += [k for k in v if k not in keys]
    w = csv.DictWriter(g, fieldnames=keys); w.writeheader(); w.writerows(vals)
print("ok", len(vals))
