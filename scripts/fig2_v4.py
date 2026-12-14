"""AI 기억 논문 v11 그림 2 (단 너비 크기, 글자 확대) (API 호출 없음)
(a) 자유회상 직후 자기 추정 대 실제 누락, (b) 자가 중단 첫 완료 선언 시점 추정 대 실제 누락, 전체 문맥, 모델별
사용: python fig2_v2.py per_speaker.csv out_dir"""
import sys, csv, hashlib, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ps_path, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
print("SHA-256", hashlib.sha256(open(ps_path, "rb").read()).hexdigest(), os.path.basename(ps_path))
ps = list(csv.DictReader(open(ps_path, encoding="utf-8-sig")))
M = [("Claude Opus 5.5", "claude", "#D55E00"), ("GPT-6.2 Sol", "gpt", "#0072B2"), ("Gemini 4 Hydrogen", "gemini", "#009E73")]
plt.rcParams.update({"font.size": 6, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(2, 3, figsize=(3.4, 2.35), sharex=True, sharey=True)
rows = [("free_true_missing", "free_est", "(a) After free recall"), ("ss_true_missing_at_stop", "ss_est_at_stop", "(b) At the first declaration")]
vals = []
for i, (tx, ty, lab) in enumerate(rows):
    for j, (name, key, col) in enumerate(M):
        ax = axs[i][j]; R = [r for r in ps if r["model"] == key]
        x = [float(r[tx]) for r in R]; y = [float(r[ty]) for r in R]
        ax.scatter(x, y, s=5, color=col, clip_on=False, zorder=3); lim = 80; ax.plot([0, lim], [0, lim], "--", color="grey", lw=0.6)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xticks([0,40,80]); ax.set_yticks([0,40,80]); ax.tick_params(length=2, pad=1)
        if i == 0: ax.set_title(name, fontsize=6.5)
        if i == 1: ax.set_xlabel("Gold-reference missing")
        if j == 0: ax.set_ylabel(lab + "\nSelf-estimated missing", fontsize=5.5)
        for a_, b_ in zip(x, y): vals.append((lab, name, a_, b_))
ax0=axs[1][1]; fig.tight_layout(pad=0.3, w_pad=1.0, h_pad=0.3); fig.savefig(f"{out}/fig2_estimate.pdf"); fig.savefig(f"{out}/fig2_estimate.png", dpi=150); plt.close(fig)
with open(f"{out}/fig2_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["panel", "model", "true_missing", "estimate"]); w.writerows(vals)
print("ok", len(vals))
