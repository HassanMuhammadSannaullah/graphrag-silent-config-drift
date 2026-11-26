# Silent Configuration Drift in GraphRAG

Code for the article **"Silent Configuration Drift in GraphRAG: A Fail-Open Prompt Fallback Disables Output-Policy Controls Without Warning"** (H. Muhammad, G. Fleury Soares, R. Chelouah; ETIS Laboratory, CY Cergy Paris Université, ENSEA).

The study compares a hybrid dense/sparse RAG baseline with GraphRAG 3.0.9 (local search) on 200 HybridQA questions, with four open-weight models served through OpenRouter (gpt-oss-20b, gpt-oss-120b, nemotron-3-nano, nemotron-3-super), each used both to build the GraphRAG index and to generate answers. It documents four silent configuration failures found in this pipeline:

| | Failure | Where in this repository |
|---|---|---|
| F1 | GraphRAG silently falls back to its default query prompt when the configured prompt file does not resolve | prompt path written by `src/graphrag_system/`; library check in `replay/demonstrate_prompt_fallback.py` |
| F2 | gpt-oss reasoning exhausts the baseline's 128-token answer cap, returning empty answers without an error | `max_answer_tokens` in `configs/hybridqa_openrouter_200q_4models_gptoss_nemotron.json`, used by `src/benchmark/baseline_rag.py`; rerun in `replay/baseline_budget_rerun.py` |
| F3 | The pipeline's query cache for GraphRAG is keyed without the prompt text | `src/benchmark/graphrag_pipeline.py` |
| F4 | The serving provider and request payloads were not logged | `src/utils/model_client.py`; full logging in `replay/` |

## Data and results

All results reported in the article (logged predictions with their full retrieved contexts, GraphRAG index tables, settings and prompts, the replay and rerun calls with costs and serving providers, and the analysis outputs) are archived on Zenodo: [10.5281/zenodo.24436066](https://doi.org/10.5281/zenodo.24436066) (concept DOI, always the latest version; v1.1 adds `results/RUN_MANIFEST.md`, which maps each folder to the original runs, the replay passes and the baseline reruns), together with release v1.0 of this repository. API keys, language-model caches and vector stores are not included.

Unpack the archive into the root of this repository. It creates `results/experiments/` and `results/analysis/`, which is the layout every script below expects.

## Repository layout

```text
src/                 pipeline: baseline, GraphRAG wrapper, model client, evaluation (scoring code used for every number)
scripts/             running the experiments and the original analyses
configs/             the two experiment configurations of the article and two generic examples
docs/                notes on the benchmark framework
data/prepared/       the prepared 200-question HybridQA subset (questions, documents, index units)
replay/              controlled replay, budget-matched baseline rerun, GraphRAG library check
results/analysis/    analysis scripts that produce the article's tables and numbers
```

## Installation

Python 3.12. The pinned versions are those used in the article (`graphrag` 3.0.9, `openai` 2.33.0).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python
```

`requirements-gpu-cu128.txt` is only needed to run local models on a GPU; the article used hosted models only.

## Reproducing the article

Commands are run from the repository root with `PYTHONPATH=.` so that `src` can be imported. Steps 1 and 2 call paid APIs; steps 3 to 5 call the API only where marked; step 6 is offline.

**1. Original runs (main experiment and ablation).** Set `OPENROUTER_API_KEY` in the environment, then:

```bash
python scripts/run_experiment_matrix.py --matrix configs/hybridqa_openrouter_200q_4models_gptoss_nemotron.json
python scripts/run_experiment_matrix.py --matrix configs/hybridqa_openrouter_200q_ablation_index_vs_generation.json
```

Building the four GraphRAG indexes consumes 37 to 102 million tokens each. The archived outputs make this step unnecessary for the analyses below. Note that these runs reproduce the original pipeline, including failures F1 to F4 (see Known issues).

**2. Controlled replay (paid API).** Re-sends every logged GraphRAG context to its generation model under the article's prompt and GraphRAG's default prompt, bypassing the engine and the cache. The key is read from a file, never from the command line:

```bash
python replay/replay_contexts.py --key-file PATH --out-dir results/experiments/hybridqa_openrouter_200q_replay/full_run_1 \
    --prompts custom default --repeats 1 --max-cost 5 --workers 24
# second pass: same command with --out-dir .../full_run_2 --first-repeat 2 --repeats 2
python replay/score_replay.py . original                      # validation: re-scores the original answers
python replay/score_replay.py . results/experiments/hybridqa_openrouter_200q_replay/full_run_1
```

A full pass is 6,400 calls and cost about US$2.1 with the pinned providers recorded in the archive.

**3. Budget-matched baseline rerun (paid API).**

```bash
python replay/baseline_budget_rerun.py --key-file PATH --out-dir results/experiments/hybridqa_openrouter_200q_baseline_budget/full_run_1
python replay/score_baseline.py . results/experiments/hybridqa_openrouter_200q_baseline_budget/full_run_1
```

**4. GraphRAG library check (offline, no API key).** Loads a copy of a workspace with the installed `graphrag` package and records which prompt a local-search engine actually holds after a working-directory change, a misspelt path and a deleted prompt file:

```bash
python replay/demonstrate_prompt_fallback.py results/experiments/hybridqa_openrouter_200q_4models_gptoss_nemotron/gpt_oss_20b/graphrag_workspace OUT_DIR
```

**5. Detection of the fallback in the original answers (offline).** `replay/default_prompt_signature.py`, `replay/offline_other_runs.py`, `replay/citation_rates.py` and `replay/compare_original.py`.

**6. Analyses and tables (offline).**

| Script | Produces |
|---|---|
| `results/analysis/analyze_replay.py . results/analysis/replay_analysis.json` | prompt effect, citation matrix, matched vs. mismatched, answer outcomes |
| `results/analysis/make_replay_tables.py results/analysis/replay_analysis.json OUT_DIR` | LaTeX tables of the replay |
| `results/analysis/analyze_replay_passes.py . OUT_JSON RUN_DIR [RUN_DIR ...]` | second pass, per-index and per-generator contrasts, pairing interaction, agreement between passes |
| `results/analysis/make_contrast_table.py OUT_JSON OUT_TEX` | within-index and within-generator contrast table |
| `results/analysis/analyze_baseline_budget.py . [full_run_1 or full_run_2]` | baseline rerun table and paired bootstrap |
| `results/analysis/analyze_reviewer1_citation_mechanism.py . OUT_DIR` | resolution of cited record identifiers against the context and the index |
| `results/analysis/analyze_reviewer2.py . . OUT_DIR`, `analyze_reviewer2_filter_residuals.py`, `analyze_reviewer2_execution_paths.py` | output-filter residue, execution-path and empty-answer checks |
| `results/analysis/analyze_reviewer3*.py` | baseline settings, context and answer budgets, context groups |

All scoring goes through `src/evaluation/`, the code that produced the published numbers, and the bootstrap uses seed 12345 with 5,000 resamples.

## Known issues (kept as they ran)

This repository is the code that produced the article's runs, so the failures it documents are left in place rather than fixed silently:

- **F1.** The local-search prompt is configured by a relative path. GraphRAG 3.0.9 resolves it against the process's working directory and, if no file is found, uses its built-in default prompt without an error or log record. Resolve prompt paths against the workspace (or make them absolute) and verify the effective prompt's hash before answering.
- **F2.** The baseline caps answers at 128 tokens, which reasoning models can consume entirely. Treat empty or length-stopped answers as failures and give reasoning models a budget that includes their reasoning.
- **F3.** The query cache key does not include the prompt text, the index contents or the decoding settings. Include a hash of all three, and bypass the cache in control runs.
- **F4.** The original runs did not log the serving provider, request payloads, token usage or finish reasons. The replay scripts log all of these per call.

The article's checklist (Table 12) lists these practices in full.

## Versions

The original runs used commit `7794bd4` with working-tree changes, including the query cache, that were committed as `1f6bcb1`. The replay, rerun, library check and analysis scripts were added afterwards without changing the pipeline code.

## License

Code: MIT (see `LICENSE`). HybridQA is distributed by its authors under its own license (https://hybridqa.github.io/).
