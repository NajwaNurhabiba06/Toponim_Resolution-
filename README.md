# End-to-End Geolocation Resolution for Indonesian Disaster Tweets Using IndoBERTweet NER, Administrative Gazetteer Retrieval, and Local LLM Disambiguation

Code, notebooks, and saved evaluation outputs for an end-to-end geolocation resolution pipeline that extracts, retrieves, and disambiguates village-level locations (`desa`/`kelurahan`) from Indonesian disaster-related tweets against the official Kemendagri administrative reference table.

## Research Objectives
1. **Extract** location (`LOC`) and parent-location (`PLOC`) spans from noisy Indonesian disaster tweets using `IndoBERTweet` Named Entity Recognition (NER).
2. **Mitigate** lexical mismatch and severe administrative name ambiguity using uniform prefix normalization (`normalize_ploc`) and an ambiguity-score gating mechanism `A(m)` grounded in the Kemendagri gazetteer.
3. **Evaluate** the effectiveness of a compact local Large Language Model (`Qwen2.5-3B-Instruct`) as a structured disambiguator compared against deterministic and `LLM-Only` baselines.
4. **Diagnose** pipeline bottlenecks via a sequential error analysis covering NER extraction, candidate retrieval, and LLM disambiguation.

## Main Results

### 1. End-to-End Pipeline & Gold-Standard Evaluation (N = 62 Resolvable Cases)
| Pipeline Stage / Variant | Exact-Match Accuracy | Key Outcome |
|---|---:|---|
| Pre-normalization baseline | 20.97% (13/62) | 34 Candidate Retrieval Errors (54.84%) |
| **Proposed Pipeline (Normalized + `A(m)` Gating + Local LLM)** | **61.29% (38/62)** | **+40.32 pp** gain; Retrieval Errors cut to 5 (8.06%) |

### 2. Baseline Comparison (`accuracy_all_eligible` and `coverage`)
| Method | Accuracy (All Eligible) | Coverage |
|---|---:|---:|
| Random Selection (5 seeds: 11, 22, 33, 44, 55) | 63.61% ± 1.38% (range: 62.30%–65.57%) | 80.33% |
| Rule-Based Hierarchical Matching | **68.85%** | **80.33%** |
| LLM-Only (`Qwen2.5-3B-Instruct`, no retrieval) | 22.95% | 22.95% |
| **Proposed Pipeline (Hybrid + Local LLM)** | **61.29%** | — |

### 3. Error Analysis (Gold Standard, N = 62 Resolvable Cases)
| Error Category | Count | Percentage (%) | Primary Cause |
|---|---:|---:|---|
| **Correct** | **38** | **61.29%** | Resolved via `accepted_unique` (`A(m) = 1`) |
| 1. Entity Recognition Error (NER) | 10 | 16.13% | `LOC` span missed by `IndoBERTweet` (`NaN`) |
| 3. Disambiguation Error (LLM) | 9 | 14.52% | 8 wrong `llm_resolved` picks + 1 `llm_invalid` |
| 2. Candidate Retrieval Error | 5 | 8.06% | Informal/non-standard names absent from Kemendagri |
| **Total** | **62** | **100.00%** | |

### Key Findings
- **Uniform administrative prefix normalization** (`normalize_ploc` applied to both `LOC` and `PLOC`) is the largest contributor to performance, reducing `no_candidate` mentions from **369 to 302** (−18.16%) and increasing `accepted_unique` resolutions from **119 to 156** (+31.09%).
- **Grounded retrieval is essential for small LLMs:** removing candidate retrieval causes `LLM-Only (Qwen2.5-3B-Instruct)` to collapse to **22.95%** accuracy and coverage. With structured Kemendagri candidates, format compliance reaches **92.72%** (191/206 ambiguous mentions).
- **Ambiguity gating `A(m)` reduces inference cost:** 156 out of 664 extracted `LOC` mentions (23.49%) are resolved deterministically without invoking the LLM.
- **Model capacity bounds disambiguation:** all 38 exact matches came from `accepted_unique`. On the 9 ambiguous gold-standard cases, zero-shot `Qwen2.5-3B-Instruct` struggled with sparse `PLOC` cues, causing the hybrid pipeline (61.29%) to trail `Rule-Based Hierarchical Matching` (68.85%).

## Dataset & Gazetteer
- **Disaster Tweet Corpus:** 4,150 labeled Indonesian crisis tweets (70% training split for `IndoBERTweet` NER), evaluated on the test split with a manually annotated village-level *gold standard* (**62 resolvable cases**).
- **Reference Gazetteer:** Official Kemendagri administrative code table (province → regency/city → district → village).
- **Note:** Raw tweets and licensed administrative tables are not redistributed inside this repository if restricted by terms of use; place your local copies in the input path specified in the notebook.

## Pipeline Architecture & Experimental Design
| Stage | Component | Description |
|---|---|---|
| 1. NER | `IndoBERTweet` | Extracts `LOC` (Recall 0.70, Precision 0.66) and `PLOC` (Recall 0.66, Precision 0.63) spans (seed 42). |
| 2. Normalization | `normalize_ploc` | Strips administrative prefixes (`desa`, `kelurahan`, `kecamatan`, etc.) uniformly from `LOC` and `PLOC`. |
| 3. Retrieval & Filtering | Hierarchical Matching | Matches mentions against Kemendagri village entries and validates parent administrative hierarchy (`PLOC`). |
| 4. Ambiguity Gating | `A(m)` Score | `A(m) = 0` → `no_candidate` (302); `A(m) = 1` → `accepted_unique` (156); `A(m) ≥ 2` → routed to LLM (206). |
| 5. Disambiguation | `Qwen2.5-3B-Instruct` | Local zero-shot LLM prompted to return a structured JSON selecting one valid `village_code`. |

### Distribution of Hierarchical Filtering (`filter_status`, N = 664 `LOC` Mentions)
| Filter Status | Count | Percentage (%) |
|---|---:|---:|
| `no_name_match` | 293 | 44.13% |
| `no_ploc_fallback` | 215 | 32.38% |
| `no_parent_match_fallback` | 87 | 13.10% |
| `ploc_filtered` | 60 | 9.04% |
| `empty_loc` | 9 | 1.36% |
| **Total** | **664** | **100.00%** |

### Distribution of Final Resolution (`resolution_status`, N = 664 `LOC` Mentions)
| Resolution Status | Count | Percentage (%) |
|---|---:|---:|
| `no_candidate` | 302 | 45.48% |
| `llm_resolved` | 191 | 28.77% |
| `accepted_unique` | 156 | 23.49% |
| `llm_invalid` | 15 | 2.26% |
| **Total** | **664** | **100.00%** |

## Repository Structure
```text
├── notebooks/
│   └── pipeline_ner_retrieval_llm.ipynb   # Main Google Colab notebook (NER → Retrieval → LLM → Eval)
├── outputs/
│   ├── ner_predictions_test_seed42.csv          # Gold vs. predicted NER spans (test split)
│   ├── location_resolution_results_test.csv     # Final resolution table (664 mentions)
│   ├── candidate_retrieval_details_test.json    # Candidate pools & raw LLM JSON outputs
│   ├── error_analysis_summary.csv               # Gold-standard sequential error breakdown
│   └── geographic_preprocessing_report.xlsx     # Kemendagri hierarchy & ambiguity audit (3 sheets)
└── README.md
```

## Setup & Reproduction
```bash
git clone https://github.com/NajwaNurhabiba06/Toponim_Resolution.git
cd Toponim_Resolution
```

**Environment:** Google Colab (GPU runtime recommended for `IndoBERTweet` and `Qwen2.5-3B-Instruct` inference).

1. Open `notebooks/pipeline_ner_retrieval_llm.ipynb` in Google Colab.
2. Mount or upload the tweet dataset and Kemendagri administrative reference table to your working directory.
3. Run all cells sequentially to reproduce NER predictions, retrieval/filtering, `A(m)` gating, local LLM disambiguation, baseline comparisons, and error analysis.
4. All exported tables, JSON details, and Excel audits are saved automatically to `/content/outputs/`.

## Output File Navigation
| Question | File |
|---|---|
| NER predictions vs. gold spans | `outputs/ner_predictions_test_seed42.csv` |
| Final `resolution_status` per mention | `outputs/location_resolution_results_test.csv` |
| Retrieved candidates & raw LLM JSON | `outputs/candidate_retrieval_details_test.json` |
| Sequential error analysis summary | `outputs/error_analysis_summary.csv` |
| Kemendagri duplicate & ambiguity report | `outputs/geographic_preprocessing_report.xlsx` |

## Limitations & Reproducibility Notes
- **Small gold-standard sample size:** The resolvable gold-standard subset contains **62 cases**, so each single case shifts exact-match accuracy by approximately **1.61 percentage points**.
- **Upstream NER recall:** Entity recognition errors (**10 cases; 16.13%**) remain the largest single bottleneck, particularly on dense multi-location tweets.
- **Zero-shot 3B LLM capacity:** Disambiguation uses `Qwen2.5-3B-Instruct` in a zero-shot setup without *few-shot prompting* or rule-based tie-breaking when `PLOC` cues are absent.
- **Informal social-media names:** Non-standard or sub-village mentions (e.g., *kampung beting*) absent from the official Kemendagri table result in `no_name_match` failures.
- **Non-determinism:** GPU inference for both NER and local LLM decoding can introduce minor variations across hardware environments.

## License & Data Usage
Original code and documentation are released for academic research purposes. Pretrained models (`IndoBERTweet`, `Qwen2.5-3B-Instruct`) and external datasets remain subject to their respective original licenses and terms of use.

## Authors
Sevi Diah Raniri, Najwa Nurhabiba, Annaura Rayyana Azis, Aurellia Saltsa Billah  
Department of Statistics, Faculty of Science and Data Analytics (FSAD)  
Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia
