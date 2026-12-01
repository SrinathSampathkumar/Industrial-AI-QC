# Phase 6A — Lineage, Split Manifests & Validation Report

**Generated (UTC):** 2026-11-25T11:57:47+00:00  
**Output Directory:** `experiments/csdei_v1/phase6A/`  
**Mode:** Read-only across all datasets, models, scalers, thresholds, Phase 4/5 reports, and production scripts.

## 1. Image Identity & Lineage Summary

- **Total inspection images indexed:** 24604
- **Distinct `exact_file_id` (`sha256`):** 10312
- **Distinct `pixel_equiv_id` (`pixel_sha256`):** 10312
- **Distinct `verified_specimen_id`:** 9180

| Relationship status | Image count | Meaning |
|---|---:|---|
| `CONFIRMED_DERIVATIVE` | 2234 | See `image_lineage.csv` |
| `EXACT_SAME_SPECIMEN` | 9687 | See `image_lineage.csv` |
| `ORIGINAL_ROOT` | 5354 | See `image_lineage.csv` |
| `PENDING_REVIEW` | 7029 | See `image_lineage.csv` |
| `UNIQUE_EXTERNAL` | 300 | See `image_lineage.csv` |

## 2. Protocol Separation Summary

### Protocol A — `OFFICIAL_MVTEC_REFERENCE` (`protocol_a_official_mvtec_reference.csv`)
- Total images: **5354**
- Official `train/good` (`eligible_patchcore_normal_train`): **3629** (of which **726** form Option A normal-only `cal_val`)
- Official `test` (`eligible_final_eval`): **1725** (never moved into training, thresholds, or scalers)

### Protocol B — `CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY` (`protocol_b_custom_csdei_v1.csv`)
- Total unique MVTec specimens: **5354**
- Split totals: `train`=3656 (`good`=2903, `anomalous`=753), `cal_val`=1214 (`good`=962, `anomalous`=252), `test`=484 (`good`=231, `anomalous`=253)
- PatchCore normal-train eligible: **2903** | cal_val eligible: **1214**
- YOLO train eligible: **3656** | YOLO val eligible: **1214**

## 3. Rare-Class Three-Way Split Feasibility (`rare_class_feasibility.csv`)

| Class | Original count | CSDEI train | CSDEI cal_val | CSDEI test | Reliable single split? |
|---|---:|---:|---:|---:|---|
| `cable__bent_wire` | 13 | 8 | 3 | 2 | False |
| `cable__cable_swap` | 12 | 7 | 2 | 3 | False |
| `cable__combined` | 11 | 7 | 2 | 2 | False |
| `cable__cut_inner_insulation` | 14 | 8 | 3 | 3 | False |
| `cable__cut_outer_insulation` | 10 | 6 | 2 | 2 | False |
| `cable__missing_cable` | 12 | 8 | 2 | 2 | False |
| `cable__missing_wire` | 10 | 6 | 2 | 2 | False |
| `cable__poke_insulation` | 10 | 6 | 2 | 2 | False |
| `grid__bent` | 12 | 8 | 2 | 2 | False |
| `grid__broken` | 12 | 7 | 2 | 3 | False |
| `grid__glue` | 11 | 6 | 2 | 3 | False |
| `grid__metal_contamination` | 11 | 6 | 2 | 3 | False |
| `grid__thread` | 11 | 7 | 2 | 2 | False |
| `pill__pill_type` | 9 | 5 | 2 | 2 | False |
| `screw__manipulated_front` | 24 | 14 | 5 | 5 | True |
| `transistor__bent_lead` | 10 | 6 | 2 | 2 | False |
| `transistor__cut_lead` | 10 | 6 | 2 | 2 | False |
| `transistor__damaged_case` | 10 | 6 | 2 | 2 | False |
| `transistor__misplaced` | 10 | 6 | 2 | 2 | False |
| `wood__color` | 8 | 4 | 2 | 2 | False |
| `wood__combined` | 11 | 6 | 3 | 2 | False |
| `wood__hole` | 10 | 6 | 2 | 2 | False |
| `wood__liquid` | 10 | 6 | 2 | 2 | False |

## 4. Open-Set Holdout Candidates (`open_set_candidates.csv` — `PENDING_REVIEW`)

- Total candidate entries listed: **29** (all marked `PENDING_REVIEW` awaiting user selection; no classes excluded or finalized yet).

## 5. Unresolved Cases (`unresolved_cases.csv`)

- Total unresolved / `PENDING_REVIEW` entries logged: **3580** (ambiguous `test_images` 256x256 items without exact stem match + `industrial_test` unverified evaluation collection).

## 6. Automated Validation Checks

- `all_checks_passed`: **True**
- Missing image paths: **0**
- Protocol A official test leakage: **0**
- Protocol B specimen cross-split leakage: **0**
- Protocol B pixel cross-split leakage: **0**
- Protocol B anomalous invalid YOLO labels: **0**
- Protocol B anomalous missing MVTec masks: **0**
