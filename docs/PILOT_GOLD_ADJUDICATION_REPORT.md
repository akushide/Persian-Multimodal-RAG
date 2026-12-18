# M19 Pilot Gold Adjudication Status

Date: 2026-12-18  
Repository branch: `research-roadmap`  
Source: Part 19 of the Iranian National Building Regulations, fifth edition (1404), 144-page PDF.

## Adjudicated dataset

- 30 unique Persian questions.
- 35 question–evidence records.
- 17 distinct page-level evidence identifiers; repeated page IDs across different questions are intentional.
- All 30 question records have `annotation_status=adjudicated`.
- All 35 evidence records have final status `adjudicated`.
- Both reviewers marked all 30 questions as approved (30/30 raw agreement).
- Both reviewers marked all 35 evidence records sufficient (35/35 for each reviewer).
- No missing question-to-evidence references or orphan evidence records were found.
- Question types: textual 10, tabular 6, visual 4, cross_modal 3, temporal_legal 3, multi_page 2, engineering 2.

## Adjudication notes

- **M19Q014:** The question specifies top-to-bottom reading of the vertical axis; the source figure on PDF p. 63 supports D, C, B, A.
- **M19Q020:** The final answer distinguishes passive elements associated with the building envelope from active mechanical and electrical systems; PDF pp. 24 and 55 are retained.
- **M19Q021:** The final answer and evidence set include PDF pp. 61, 62, and 72. The latter supports conversion of non-electric carriers; source-stated factors are 9.5 kWh/m³ for natural gas and 9.2 kWh/L for gas oil.
- **M19Q024:** This is a constructed engineering benchmark question, not a verbatim question from the regulation.

## Agreement interpretation

Raw categorical agreement is 100% for question approvals and evidence sufficiency. Cohen's kappa is not reported because both reviewers assigned the same single positive category to every item, leaving no label variation. Raw agreement should not be interpreted alone as proof of annotation reliability; source-based adjudication and evidence traceability are reported separately.

## Retrieval evaluation status

The earlier Text, Visual, and Hybrid runs were reported as structurally valid (30 queries per method, top-k=10). The three JSONL run artifacts are not included in the currently accessible working directory or this repository snapshot. Therefore Recall@K, Precision@K, MRR@K, and nDCG@K have **not** been recalculated against this adjudicated Gold set. Restore the exact JSONL files or rerun all three methods using the frozen question CSV before making any comparative performance claim.

No method is currently claimed to be superior.
