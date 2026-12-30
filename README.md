# Scientific Rewrite Verification (ACL 2027 Draft)

Public code and manuscript snapshot for *When Numbers Stay the Same: Limitations of Verification in Scientific Text Rewriting*.

> **Scope note:** This public repository contains the **source code, evaluation/audit scripts, configuration template, and latest LaTeX manuscript + compiled PDF** only. Raw/internal training datasets, unblinding keys, audit logs, and fine-tuned model weights are intentionally excluded.

## Repository Layout

| Path | Description |
| :--- | :--- |
| `paper/` | Latest ACL LaTeX manuscript (`main.tex`, `sections/`, `figures/`, `custom.bib`, `main.pdf`), `Makefile`, and submission preflight checks. |
| `src/verifiers/` | Deterministic Stage 1 rule checker (`check_econ_rewrite_en.py`). |
| `src/core/` | Core auditing, perturbation, annotation scoring, IAA, and statistical aggregation scripts. |
| `src/three_tier/` | Stage 1–3 read-only candidate selection, retry, and Stage 1+3 ablation pipeline scripts. |
| `src/baselines/` | Prompt, selector, and detector baseline scripts. |
| `src/detectors/` | Multi-detector evaluation panel, adaptive/independent detector evaluation, and table printers. |
| `src/p1_experiments/` | P1 extensions (RoBERTa, DeBERTa-v3-Large, ModernBERT-Large, Qwen3-4B-Instruct LoRA baseline). |
| `src/usability_v2/` | Follow-up evaluation and paired blind scoring scripts. |
| `src/blind_eval/` | Wave-1 & Wave-2 two-stage paired blind evaluation builders and scoring scripts. |
| `scripts/` | Utility scripts (e.g., weight linking helper). |
| `requirements.txt` | Minimal CPU audit dependencies. |
| `config.example.json` | Placeholder API configuration template (no secrets). |

## Quick Setup

```bash
python3 -m pip install -r requirements.txt
cp config.example.json config.json  # optional: fill API keys locally
```

To rebuild the manuscript PDF inside `paper/`:

```bash
cd paper && make
```

## Note on Excluded Data

Some training, evaluation, and unblinding scripts in `src/` reference local paths (e.g., `data/`, `internal_only/`, `models/`) that are excluded from this public release for data-governance and blind-review hygiene.
