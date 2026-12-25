# Indonesian Disaster Tweet Geolocation Resolution

End-to-end geolocation resolution pipeline for Indonesian disaster tweets combining **IndoBERTweet NER**, **Kemendagri administrative candidate retrieval**, **ambiguity-score gating `A(m)`**, and local LLM disambiguation using **`Qwen2.5-3B-Instruct`**.

## Pipeline Overview
1. **Named Entity Recognition (NER):** Extracts `LOC` and `PLOC` spans using IndoBERTweet.
2. **Candidate Retrieval & Normalization:** Matches extracted mentions against the Kemendagri administrative table using uniform prefix normalization (`normalize_ploc`).
3. **Ambiguity Gating (`A(m)`):**
   - `A(m) = 0`: `no_candidate`
   - `A(m) = 1`: `accepted_unique` (resolved deterministically without LLM)
   - `A(m) >= 2`: routed to LLM disambiguation
4. **LLM Disambiguation:** `Qwen2.5-3B-Instruct` selects the best matching village code from the filtered candidates.

## Key Results (Gold Standard, N = 62 Resolvable Cases)
- **End-to-End Exact-Match Accuracy:** **61.29%** (38/62)
- **Pre-Normalization Baseline Accuracy:** 20.97% (13/62)
- **LLM Format Compliance (206 Ambiguous Mentions):** **92.72%** (191 `llm_resolved`, 15 `llm_invalid`)
- **Error Breakdown:**
  - Correct: 38 (61.29%)
  - Entity Recognition Error (NER): 10 (16.13%)
  - Disambiguation Error (LLM): 9 (14.52%)
  - Candidate Retrieval Error: 5 (8.06%)

## Repository Contents
- `*.ipynb`: Main Google Colab notebook containing the full pipeline.
- `outputs/`: Exported evaluation results (`ner_predictions_test_seed42.csv`, `location_resolution_results_test.csv`, `candidate_retrieval_details_test.json`, `error_analysis_summary.csv`, `geographic_preprocessing_report.xlsx`).
