"""AI 기억 논문 v8 그림 1~3 (API 호출 없음)
fig1: 세 모델 x 조건별 재현율(전체 문맥: 자유회상, 다시 묻기, 자가 중단 선언 시점 / 압축: 자유회상, 다시 묻기)
fig2: 자유회상 직후 자기 추정 대 실제 누락(전체 문맥), 모델별
fig3: 자가 중단 실행의 재질문 턴별 누적 재현율과 첫 완료 선언 비율, 모델별
신뢰구간: 대화 단위 군집 부트스트랩 10,000회, seed 20261214
사용: python fig_v8.py out_dir claude_metrics[,..] gpt_metrics gemini_metrics per_speaker.csv stoprule_speakers.csv"""
import sys, csv, random, hashlib, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
MF = {"Claude Opus 5.5": sys.argv[2].split(","), "GPT-6.2 Sol": sys.argv[3].split(","), "Gemini 4 Hydrogen": sys.argv[4].split(",")}
KEY = {"Claude Opus 5.5": "claude", "GPT-6.2 Sol": "gpt", "Gemini 4 Hydrogen": "gemini"}
PS, SR = sys.argv[5], sys.argv[6]
for fs in list(MF.values()) + [[PS], [SR]]:
    for p in fs:
        print("SHA-256", hashlib.sha256(open(p, "rb").read()).hexdigest(), os.path.basename(p))
COL = {"Claude Opus 5.5": "#D55E00", "GPT-6.2 Sol": "#0072B2", "Gemini 4 Hydrogen": "#009E73"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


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


rec = {}
for m, fs in MF.items():
    for f in fs:
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            if r["memory"] in ("full", "compact") and r["condition"] in ("free", "more"):
                rec[(m, r["memory"], r["condition"], r["conv"], r["speaker"])] = float(r["recall"])
ps = list(csv.DictReader(open(PS, encoding="utf-8-sig")))
for r in ps:
    m = [k for k, v in KEY.items() if v == r["model"]][0]
    rec[(m, "full", "selfstop", r["conv"], r["speaker"])] = float(r["ss_recall_at_stop"])

conds = [("full", "free", "Full context\nfree recall"), ("full", "more", "Full context\nasked again"),
         ("full", "selfstop", "Full context\nat first 'complete'"), ("compact", "free", "Compaction\nfree recall"),
         ("compact", "more", "Compaction\nasked again")]
vals = []
fig, ax = plt.subplots(figsize=(7.2, 3.0))
w = 0.26
for i, m in enumerate(MF):
    xs, ys, lo, hi = [], [], [], []
    for j, (mem, cond, lab) in enumerate(conds):
        pr = [(k[3], v) for k, v in rec.items() if k[0] == m and k[1] == mem and k[2] == cond]
        if not pr:
            continue
        mu, a, b = boot(pr); xs.append(j + (i - 1) * w); ys.append(mu); lo.append(mu - a); hi.append(b - mu)
        vals.append({"figure": "fig1", "model": m, "memory": mem, "condition": cond, "mean": round(mu, 4), "ci_lo": round(a, 4), "ci_hi": round(b, 4), "n": len(pr)})
    ax.bar(xs, ys, w * 0.95, color=COL[m], label=m, yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
ax.set_xticks(range(len(conds))); ax.set_xticklabels([c[2] for c in conds]); ax.set_ylim(0, 1); ax.set_ylabel("Recall of gold facts")
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
fig.tight_layout(); fig.savefig(f"{out}/fig1_recall.pdf"); fig.savefig(f"{out}/fig1_recall.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True, sharey=True)
for ax, m in zip(axs, MF):
    R = [r for r in ps if r["model"] == KEY[m]]
    x = [float(r["free_true_missing"]) for r in R]; y = [float(r["free_est"]) for r in R]
    ax.scatter(x, y, s=14, color=COL[m]); lim = 80; ax.plot([0, lim], [0, lim], "--", color="grey", lw=0.8)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_title(m, fontsize=9); ax.set_xlabel("True number missing")
    for a_, b_ in zip(x, y):
        vals.append({"figure": "fig2", "model": m, "true_missing": a_, "estimate": b_})
axs[0].set_ylabel("Self-estimated missing")
fig.tight_layout(); fig.savefig(f"{out}/fig2_estimate.pdf"); fig.savefig(f"{out}/fig2_estimate.png", dpi=200); plt.close(fig)

sr = list(csv.DictReader(open(SR, encoding="utf-8-sig")))
fig, ax = plt.subplots(figsize=(7.2, 2.8)); ax2 = ax.twinx()
T = 10
for i, m in enumerate(MF):
    R = [r for r in sr if r["model"] == KEY[m]]
    curves = [(r["conv"], [float(v) for v in r["recall_by_turn"].split()]) for r in R]
    mu, lo, hi = [], [], []
    for t in range(T + 1):
        a, b, c = boot([(cv, cu[t]) for cv, cu in curves]); mu.append(a); lo.append(b); hi.append(c)
        vals.append({"figure": "fig3", "model": m, "turn": t, "mean": round(a, 4), "ci_lo": round(b, 4), "ci_hi": round(c, 4)})
    ax.plot(range(T + 1), mu, "-o", ms=3, color=COL[m], label=m); ax.fill_between(range(T + 1), lo, hi, color=COL[m], alpha=0.15, lw=0)
    dec = [int(r["declared_turn"]) for r in R if r["declared_turn"] not in ("", "None")]
    share = [sum(1 for d in dec if d <= t) / len(R) for t in range(1, T + 1)]
    ax2.bar([t + (i - 1) * 0.25 for t in range(1, T + 1)], share, 0.24, color=COL[m], alpha=0.25)
    for t, s in zip(range(1, T + 1), share):
        vals.append({"figure": "fig3", "model": m, "turn": t, "share_declared_by_turn": round(s, 3)})
ax.set_xlabel("Further requests after free recall"); ax.set_ylabel("Recall of gold facts"); ax.set_ylim(0.5, 1.0)
ax2.set_ylabel("Share declared complete (bars)"); ax2.set_ylim(0, 3.2); ax2.set_yticks([0, 0.5, 1.0])
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False); ax.set_xticks(range(T + 1))
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
fig.tight_layout(); fig.savefig(f"{out}/fig3_selfstop.pdf"); fig.savefig(f"{out}/fig3_selfstop.png", dpi=200); plt.close(fig)

keys = []
for v in vals:
    keys += [k for k in v if k not in keys]
with open(f"{out}/figure_values.csv", "w", newline="", encoding="utf-8-sig") as f:
    w_ = csv.DictWriter(f, fieldnames=keys); w_.writeheader(); w_.writerows(vals)
print("done")
