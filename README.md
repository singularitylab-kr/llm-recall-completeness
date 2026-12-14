# It Is Not All There: code and data

Code, prompts, protocols, model outputs, metrics and synthetic dialogues for the paper
"It Is Not All There: LLM Assistants Declare Their Recall of a User's History Complete Too Early" by Jae Hyun Park, 2026.

## Paper and citation

The paper is archived on Zenodo. DOI 10.5281/zenodo.25192343 always resolves to its latest version, https://doi.org/10.5281/zenodo.25192343.
This code and data package is archived on Zenodo with DOI 10.5281/zenodo.25198447, https://doi.org/10.5281/zenodo.25198447,
and mirrored at https://github.com/singularitylab-kr/llm-recall-completeness.
Section, table and figure numbers follow version 1.2 of the paper. This repository is release 1.2; the Zenodo package 25198447 is release 1.1, which differs only in the x-axis label of Figure 2 ("True number missing", now "Gold-reference missing") and the script that draws it.
If you use this code or data, please cite the paper and the package:

```bibtex
@misc{park2026notallthere,
  author    = {Park, Jae Hyun},
  title     = {It Is Not All There: {LLM} Assistants Declare Their Recall of a User's History Complete Too Early},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25192343},
  url       = {https://doi.org/10.5281/zenodo.25192343}
}

@misc{park2026notallthere_data,
  author    = {Park, Jae Hyun},
  title     = {It Is Not All There: Code and Data},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25198447},
  url       = {https://doi.org/10.5281/zenodo.25198447}
}
```

`CITATION.cff` holds the same information.

## Quick start

1. Download `locomo10.json` from https://github.com/snap-research/locomo. The scripts check its SHA-256,
   `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
2. `python -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.lock`
3. Rebuild every table and figure from the recorded outputs, with no API calls, using the commands in the table below.
4. To run new calls, set `PILOT_CLAUDE_KEY`, `PILOT_OPENAI_KEY` or `PILOT_GEMINI_KEY`, run a script with
   `--dry-run` first (it prints the number of calls and makes none), then with `--budget-usd N`. A run resumes from
   `OUT/calls.jsonl`; copying a file from `results/logs/` there replays the recorded outputs at no cost.

Model outputs are not deterministic, so new calls will differ in detail from the recorded ones. The paper uses the recorded outputs.

## Layout

| Path | Content |
|---|---|
| `scripts/` | Experiment and analysis scripts. File names are kept as run, because the scripts import each other. Comments are partly in Korean. |
| `protocols/` | The comparison protocol (v1, v2, amendment v5 for the same-list test) and the additional-experiment protocol (v3, v4), written in Korean before the runs they govern. In the public copies, times of day and the budget line of section 7 were removed, so their hashes differ from the private originals. |
| `data/synthetic/` | The ten synthetic dialogues with planted facts and the generation report. |
| `results/logs/` | Every model call: tag, model, stop reason, token usage, cost estimate, raw structured output and the call date. |
| `results/metrics/` | One row per speaker and condition, built from the logs. |
| `results/analysis/` | Outputs of the analysis scripts that the paper's tables report. |
| `figures/` | Figures 1 to 3 and `figure_values.csv`. |

## Results and the scripts that produce them

| Paper item | Script | Input | Output |
|---|---|---|---|
| Table 1 (main results), H1 to H5 | `scripts/xmodel_analysis_v1.py` | `results/metrics/*_main*.csv` | `results/analysis/hypotheses.csv`, `per_speaker.csv` |
| Figure 1 and Section 4.1 (self-stopping) | `scripts/selfstop_analysis_v1.py`, `scripts/fig3_v2.py` (figure; `scripts/fig_v8.py` gives the same values) | `results/logs/*selfstop*`, metrics | `figures/` |
| Figure 2 and Table 2 (estimates, calibration) | `scripts/fig2_v4.py`, `scripts/calib_v1.py` | main metrics | `figures/fig2_estimate.pdf`, `results/analysis/calibration.csv` |
| Section 4.2 and Table 9 (same-list test) | `scripts/pair_v1.py`, `scripts/pair_analysis_v1.py` | `results/logs/same_list/` | `results/analysis/same_list_*.csv` |
| Section 4.3 (asking again, month cues) | `scripts/main_v9.py`, `scripts/month_cued_analysis_v1.py` | `results/logs/month_cued/`, main metrics | `results/analysis/month_cued_summary.csv` |
| Table 3, Tables 11 and 12 (wording ablation) | `scripts/ablate_v1.py`, `scripts/ablate_analysis_v1.py` | `results/logs/ablation/` | `results/analysis/ablation_*.csv` |
| Section 4.5 and Appendix C (compaction) | `scripts/sumcheck_v1.py`, `scripts/compact_abl_v1.py` | summary-check and compaction logs | `results/metrics/compaction_*.csv` |
| Table 4 and Section 4.6 (synthetic dialogues) | `scripts/synth_gen_v1.py`, `scripts/synth_run_v1.py`, `scripts/synth_analysis_v1.py` | `data/synthetic/`, `results/logs/synthetic/` | `results/analysis/synthetic_*.csv` |
| Section 4.7, Appendix B and Table 8 (re-runs, stopping rules, fixed budgets) | `scripts/recapture_v1.py`, `scripts/stoprule_v1.py`, `scripts/more_turns_v1.py`, `scripts/fixed_budget_v1.py` | main logs | `results/analysis/recapture_*.csv`, `stoprule_*.csv`, `fixed_budget*.csv` |
| Section 4.8 and Table 7 (judges, human check) | `scripts/crossjudge_v1.py`, `scripts/selfpref_v1.py` | `results/logs/crossjudge/` | `results/analysis/crossjudge_*.csv`, `results/human_check/` |
| Section 4.2 and Appendix H (omission estimates in gold-fact units) | `scripts/unit_adjust_v1.py` | `results/metrics/{claude_main_v3,gpt_main,gemini_main}.csv` | `results/analysis/unit_adjust.csv` |
| Tables 5, 6, 10, 13 and 14 (appendix) | `scripts/app_tables_v1.py`, `scripts/main_v3.py`, `scripts/stats_v2.py`, `scripts/outlen_v2.py`, `scripts/tokens_extra_v1.py` | metrics and token logs | `results/analysis/tokens_*.csv` |

Each analysis script prints the SHA-256 of its inputs; `SHA256SUMS` lists every file in this release.

## Experiment identifiers

Log tags have the form `conv/speaker/memory/condition[/request]`, for example `conv-26/Caroline/full/selfstop/3`.
Memory is `full`, `rag`, `rag_dated`, `compact` or `none`; condition is `free`, `free#r1`, `free#r2` (independent
repeats), `more` (asked again), `selfstop`, `cued` (month cues), `selfcue`, `nocontext`, ablation cells `E?L?J?`
and `onecall`. Judge calls add `/judge/N`.

## Privacy and times

Timestamps in the released logs were truncated to the date (UTC); times of day were removed. The full-precision
originals are kept privately by the author.

## Licenses

- Code, paper text, figures, protocols and synthetic dialogues: CC BY 4.0, see `LICENSE`.
- Logs, metrics and analysis outputs derived from LoCoMo: CC BY-NC 4.0, see `LICENSE-DATA.md`.

## Notes

- Recall labels are model judgments. `results/human_check/human_check_labels.csv` holds two human raters' checks of 77 judge-accepted items: rater 1 is the author, rater 2 a volunteer rater unrelated to the research; both were blind to the assistant and to the item's position in the run. Only the labels are released.
- Costs in the logs are the scripts' estimates from token counts and list prices, not invoices.
- `PILOT_*` key names are used because the authoring environment filtered `ANTHROPIC_*` variables; the scripts also read the providers' standard variable names.
