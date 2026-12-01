# Implementation roadmap

This is a staged plan; it authorises no training, data mutation, dependency installation, or application rewrite in the current session.

| Phase | Tasks | Planned files/outputs | Dependencies | Risks | Completion criteria |
|---|---|---|---|---|---|
| 0 — Audit | Preserve Git state; inventory models/data; verify experiments/tests. | `reports/research/*` (this delivery). | Repository access. | Misreading historical artefacts. | Audit evidence and limitations documented. |
| 1 — Literature | Maintain source table, dataset/licence register, method shortlist. | `reports/research/literature_review.md`, `references.bib` later. | Primary sources. | Citation/metric fabrication. | Each claim has primary link; incomparable metrics labelled. |
| 2 — Gap | Pre-register research question, hypotheses, endpoints, reviewer risks. | `experiments/csdei_v1/protocol.md`. | Phases 0–1. | “Novelty by combination.” | Falsifiable hypotheses and null-result interpretation agreed. |
| 3 — Architecture selection | Select one CSDEI policy version and resource budget; freeze V2 as baseline. | `experiments/csdei_v1/configs/policy_v1.yaml`, editable Mermaid diagram. | Gap approval. | Changing rule after test inspection. | Versioned policy and decision rationale locked before test. |
| 4 — Dataset improvement | Generate hashes/manifests; split fit/calibration without moving raw files; source/annotation/provenance QA; approve or reject candidates. | `data_manifests/*.csv`, `data_cards/*.md`, `provenance/*.csv`; read-only source links. | Data owner/licence/annotation authority. | Leakage, semantic mismatch, licence breach. | Hash audit, no-overlap check, explicit approval log. |
| 5 — Baseline reproduction | Reproduce V2 inference and train/recalibrate PatchCore/B3 on manifests; repair tests. | `experiments/*/runs/<id>/manifest.json`, metrics/predictions; `tests/` only after approval. | Frozen splits, reproducible environment. | Threshold leakage, hidden model mismatch. | All baselines generate prediction tables from exact model/checksum; no test-tuned threshold. |
| 6 — Proposed methodology | Implement policy as a small isolated module and schema; add decision reasons/version IDs. | Proposed: `scripts/inference/selective_policy.py`, `configs/policies/csdei_v1.yaml`, unit tests. | Phase 5; approval to change source. | Coupling/rewrite creep. | Deterministic unit/contract tests and offline replay match specification. |
| 7 — Controlled experiments | Run pre-registered B1–B4/P comparisons; log resource measurements. | `experiments/csdei_v1/results/`, raw prediction parquet/CSV, environment capture. | GPU time; all above frozen. | OOM, non-comparable configs. | Complete seeds/cohorts and resource telemetry. |
| 8 — Ablation/comparison | Run listed ablations, CI/bootstrap, per-class/error analysis. | Tables, figures, failure taxonomy. | Phase 7 raw predictions. | Multiple-comparison fishing. | All planned ablations reported, including negative results. |
| 9 — Integration | Add API `REVIEW` semantics, model manifest, true history/analytics only after offline success. | `backend/app.py`, frontend schemas/components/hooks, migrations/storage design. | Phase 8 approval. | Promoting experimental code into production. | Backward-compatible API tests, access control, UI shows model/version/reason. |
| 10 — Optimisation/testing | Validate FP16/ONNX/runtime alternatives; security review; load/soak/failure tests. | Export scripts, benchmark reports, deployment config. | Stable accepted model. | Numerical drift, misleading latency. | Correctness equivalence and P95 VRAM/latency budget met. |
| 11 — Paper | Write only performed methods/results; package reproducibility archive. | Manuscript, appendix, dataset/model cards, code release checklist. | All experiment outputs. | Fabricated/overclaimed result. | Every result traceable to manifest, command, and artefact. |

## Recommended next implementation step

Request approval for **Phase 4 only**: create read-only immutable manifests and a leakage detector for current V2/train/validation/PatchCore sources. Do not train or alter data. This unlocks scientifically meaningful baseline reproduction while protecting the existing V2 experiment.

## File ownership convention for future work

```text
experiments/<experiment_id>/
  protocol.md                 # pre-registered question/endpoints
  configs/                    # immutable copies of run configuration
  manifests/                  # data/model/environment hash manifests
  runs/<run_id>/              # append-only logs, raw predictions, metrics
  figures/                    # generated from saved raw tables
data_cards/                   # licences, provenance, annotation rules
```

Existing `runs/`, `models/`, `datasets/`, and V2 artifacts remain read-only baselines. Never make a new experiment depend on an ambiguous “latest” path.

