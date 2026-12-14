"""AI 기억 논문 v8.1 그림 2 (API 호출 없음)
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
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
rows = [("free_true_missing", "free_est", "(a) After free recall"), ("ss_true_missing_at_stop", "ss_est_at_stop", "(b) At the first declaration")]
vals = []
for i, (tx, ty, lab) in enumerate(rows):
    for j, (name, key, col) in enumerate(M):
        ax = axs[i][j]; R = [r for r in ps if r["model"] == key]
        x = [float(r[tx]) for r in R]; y = [float(r[ty]) for r in R]
        ax.scatter(x, y, s=14, color=col); lim = 80; ax.plot([0, lim], [0, lim], "--", color="grey", lw=0.8)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        if i == 0: ax.set_title(name, fontsize=9)
        if i == 1: ax.set_xlabel("True number missing")
        if j == 0: ax.set_ylabel(lab + "\nSelf-estimated missing", fontsize=8)
        for a_, b_ in zip(x, y): vals.append((lab, name, a_, b_))
fig.tight_layout(); fig.savefig(f"{out}/fig2_estimate.pdf"); fig.savefig(f"{out}/fig2_estimate.png", dpi=150); plt.close(fig)
with open(f"{out}/fig2_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["panel", "model", "true_missing", "estimate"]); w.writerows(vals)
print("ok", len(vals))
