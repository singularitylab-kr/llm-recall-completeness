"""AI 기억 논문 v8.1 부록 표 생성 (API 호출 없음): 문구 8칸+상호작용, 시험 대화 제외 가설표, 조건별 토큰·비용
사용: python app_tables_v1.py cells.csv interactions.csv hypotheses.csv tokens_by_condition.csv out.tex"""
import sys, hashlib, os, pandas as pd
cells, inter, hyp, tok, out = sys.argv[1:6]
for p in (cells, inter, hyp, tok): print("SHA-256", hashlib.sha256(open(p,'rb').read()).hexdigest(), os.path.basename(p))
M = [("claude","Claude"),("gpt","GPT"),("gemini","Gemini")]
def neg(x, f="{:.3f}"):
    s = f.format(x); return f"${s.replace('-', '-')}$" if x < 0 else s
L = []
c = pd.read_csv(cells, encoding="utf-8-sig")
L += [r"\section{Wording ablation, all cells}\label{app:ablation}", "",
      r"Table~\ref{tab:cells} gives recall after three further requests in each of the eight cells, and Table~\ref{tab:inter} the interactions, scaled like the main effects in Table~\ref{tab:ablation}. No interaction survived Holm correction; the largest was L$\times$J for Gemini, $+0.024$ with $p_{\text{Holm}}=0.086$.", "",
      r"\begin{table}[h]", r"\centering\small", r"\caption{Recall after free recall and three further requests, by wording cell, as means over 10 speakers per model. E: ``Be exhaustive'', L: empty list allowed, J: completeness judgment; 1 means present.}\label{tab:cells}",
      r"\begin{tabular}{lrrr}", r"\toprule", r"Cell (E L J) & Claude & GPT & Gemini\\", r"\midrule"]
for cell in ["E0L0J0","E0L0J1","E0L1J0","E0L1J1","E1L0J0","E1L0J1","E1L1J0","E1L1J1","onecall"]:
    lab = "Single long request" if cell == "onecall" else f"{cell[1]} {cell[3]} {cell[5]}"
    if cell == "onecall": L.append(r"\midrule")
    v = [c[(c.model==m)&(c.cell==cell)].recall.iloc[0] for m,_ in M]
    L.append(lab + " & " + " & ".join(f"{x:.3f}" for x in v) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
it = pd.read_csv(inter, encoding="utf-8-sig")
L += [r"\begin{table}[h]", r"\centering\small", r"\caption{Interactions of the wording factors, with 95\% cluster-bootstrap intervals and Holm-corrected dialogue-level sign tests over the four interactions within each model.}\label{tab:inter}",
      r"\setlength{\tabcolsep}{3pt}\footnotesize", r"\begin{tabular}{lrrr}", r"\toprule", r"Interaction & Claude & GPT & Gemini\\", r"\midrule"]
for k in ["ExL","ExJ","LxJ","ExLxJ"]:
    row = []
    for m,_ in M:
        r = it[(it.model==m)&(it.interaction==k)].iloc[0]
        row.append(f"{neg(r.effect)} ({neg(r.ci_lo)}, {neg(r.ci_hi)}) $p$={r.p_holm:.2f}")
    L.append(k.replace("x", r"$\times$") + " & " + " & ".join(row) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
h = pd.read_csv(hyp, encoding="utf-8-sig")
L += [r"\section{Excluding the pilot dialogue}\label{app:pilot}", "",
      r"GPT was piloted on conv-26 before the protocol was fixed. Table~\ref{tab:pilot} repeats the pre-specified tests for GPT and Gemini without that dialogue ($n=9$ dialogues).", "",
      r"\begin{table}[h]", r"\centering\small", r"\caption{Pre-specified hypotheses with and without conv-26: mean, dialogue-level sign test after Holm correction (H5 is an equivalence check with margin 0.03), and verdict.}\label{tab:pilot}",
      r"\setlength{\tabcolsep}{3pt}\footnotesize", r"\begin{tabular}{llrrlrrl}", r"\toprule", r" & & \multicolumn{3}{c}{All 10 dialogues} & \multicolumn{3}{c}{Without conv-26}\\", r"Model & H & Mean & $p_{\text{Holm}}$ & Verdict & Mean & $p_{\text{Holm}}$ & Verdict\\", r"\midrule"]
for m, name in M[1:]:
    for H in ["H1","H2","H3","H4","H5"]:
        a = h[(h.set==f"{m}: all")&(h.hyp==H)].iloc[0]; b = h[(h.set==f"{m}: excl conv-26")&(h.hyp==H)].iloc[0]
        def pv(r): return "" if pd.isna(r.p_dlg_holm) else f"{r.p_dlg_holm:.3f}"
        def vd(r): return {"replicated":"held","not replicated":"not held","partial":"partial"}.get(r.verdict, "held")
        L.append(f"{name if H=='H1' else ''} & {H} & {neg(a['mean'],'{:.2f}')} & {pv(a)} & {vd(a)} & {neg(b['mean'],'{:.2f}')} & {pv(b)} & {vd(b)}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
t = pd.read_csv(tok, encoding="utf-8-sig")
L += ["%TOKTABLE", r"\begin{table}[h]", r"\centering\small", r"\caption{Calls, tokens and cost per speaker by condition, as means over 20 speakers. Output counts visible text; reasoning counts the provider's reported thinking or reasoning tokens.}\label{tab:tokens}",
      r"\setlength{\tabcolsep}{3pt}\footnotesize", r"\begin{tabular}{lllrrrrr}", r"\toprule", r"Assistant & Memory & Condition & Calls & Input & Output & Reasoning & USD\\", r"\midrule"]
CN = {"free":"Free","more":"Asked again","selfstop":"Self-stopping","cued":"Month cues","selfcue":"Self-cues"}
for m, name in M:
    for mem in ["full","compact"]:
        for cond in ["free","more","selfstop","cued","selfcue"]:
            r = t[(t.model==m)&(t.memory==mem)&(t.condition==cond)]
            if len(r)==0: continue
            r = r.iloc[0]
            L.append(f"{name} & {'Full' if mem=='full' else 'Compaction'} & {CN[cond]} & {r.calls_per_speaker:.1f} & {int(r.input_tokens_per_speaker):,} & {int(r.visible_output_tokens_per_speaker):,} & {int(r.reasoning_tokens_per_speaker):,} & {r.cost_usd_per_speaker:.3f}" + r"\\")
    if m != "gemini": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open(out,"w",encoding="utf-8").write("\n".join(L)+"\n"); print("ok", len(L))
