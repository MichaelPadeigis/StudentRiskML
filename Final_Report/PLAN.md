# Final Report Plan (Group 13)

**Due: Thursday, December 10, 2026**, submitted to A2L as one zip (report PDF + code + data).

## What the assignment asks for

- A PDF built from the **same ACL LaTeX template** as the progress report. Extra packages are fine, but don't change the formatting much.
- **At least 6 pages of text, not counting figures and tables.** If a figure takes up space, write more to make up for it.
- Start from the progress report. **Remove "Feedback and Plans"** and **add "Progress" and "Error Analysis"**.
- **At least 7 references, with at least 5 published studies**, discussed in the text rather than just listed.
- **Submission zip:** the report PDF, the code, and `data.csv` (0.8 MB, under the 50 MB limit, so include it).

## Sections, weights and owners

Owners as agreed by the team on Dec 10. The **Exp** column lists the experiment scripts that feed each section (see the next table).

| # | Section | Weight | Starting point | What's left | Exp | Owner | Status |
|---|---|---:|---|---|---|---|---|
| 1 | Introduction + Related Work | 10% | Copied from PR §1–2 | Expand the problem statement, tie each paper to our choices, say whether related work changed our direction, maybe add 1–2 references | – | Vikash | Not started |
| 2 | Dataset | 5% | Copied from PR §3 | Add "Changes since the progress report" (3-class data, engineered features) | 4, 5 | Jack | Drafting |
| 3 | Features and Inputs | 5% | Copied from PR §4 | Engineered features and why; how inputs were varied (ablations) | 4 | Jack | Drafting |
| 4 | Implementation | 20% | Copied from PR §5 | Tuning, controlled comparison, cutoff, 3-class model; name the trained baseline we beat | 1, 2, 3, 5 | Michael | Not started |
| 5 | Evaluation | 15% | Copied from PR §6; numbers moved into Table 2 | Fill the split table and results table; discuss whether our metrics were adequate | 1, 2, 3, 5 | Vikash | Not started |
| 6 | Progress | 10% | **New**: the 5 PR plan items are listed | One paragraph per item: done? what we found? did the plan change, and why? | all | Jack | Drafting |
| 7 | Error Analysis | 20% | **New**: confusion matrices already in | High-error cases, errors by subgroup, differences between models, fixes | 6 (+3, 5) | Michael | Not started |
| 8 | Team Contributions | 5% | PR version kept as a comment | Rewrite to cover the whole project, at least one sentence per member, no "all contributed equally" | – | All | Not started |

Status values: Not started / Drafting / Needs review / Done

## Decisions (Dec 10), so start from these

Michael, these are already in the code. The experiments build on them.

1. **Enrollment feature set is now 26 features, not 24.** `Curricular units 1st sem (credited)` and `(enrolled)` are fixed at registration (credited = credit recognized from earlier studies), so they move to enrollment. The after-semester-1 set stays at 30. Code: `KNOWN_AT_ENROLLMENT` in `train.py`, with a test in `test_pipeline.py`. **`outputs/` has not been regenerated yet:** rerun `train.py --timing both` in the project venv (scikit-learn 1.8.0 from `requirements-lock.txt`). The enrollment numbers in Table 2 and Section 5 will change.
2. **Engineered features (exp4), revised after the Course 171 finding below:** `sem1_no_units_recorded` (enrolled == 0), `sem1_zero_approved` (approved == 0 **and** enrolled > 0), `sem1_pass_rate` = approved/enrolled, and `sem1_exam_success` = approved/evaluations. A rate with a 0 denominator is left as NaN and filled by the pipeline's median imputer, which is fitted on the training folds only. They're implemented in `add_engineered()`. **Whether the final models use them depends on the exp4 result.** State the decision in report §3.1, §4 and Table 2. If they're kept, the §3.2 ablation includes them as an `engineered` group.
3. **3-class split (exp5):** the binary split is unchanged, and the 794 Enrolled students are split 80/20 on their own with seed 42. Train 3,539 (1,767 G / 1,137 D / 635 E), test 885 (442 / 284 / 159). Implemented in `load_three_class()`.
4. **Dataset:** the 73 removed columns were empty spreadsheet columns, so no data was lost.
5. **Course 171 missing data:** 180 students (all in Course 171, 180 of its 215) have 0 units enrolled and 0 evaluations in both semesters, so all their curricular fields are 0. Their outcomes are close to even (77 D / 75 G / 28 E), so this is missing data, not failure. They're a quarter of the 718 zero grades; without them, 92% of zero-grade students drop out (79% with them). We keep these students and flag them (decision 2). **Where it matters:** report §2.3 (new bullet), §3.1 (features), §6 (zero-grade item and TA feedback), §7.3 (exp6 **must** report this subgroup: expect false positives among its graduates).
6. **Table 1 group "Enrollment" is renamed "Admission"** (report and the exp4 `FEATURE_GROUPS`), so it isn't confused with the enrollment *feature set* (26 features).
8. **The 24→26 move is tested, not assumed ("option 2").** The dataset's own documentation lists 1st-sem `credited` and `enrolled` under "Academic data at the end of 1st semester" and never defines "credited". So the move (decision 1) is **our interpretation**, based on the data pattern: credited units cluster in transfer and change-of-course admissions and persist into sem 2. To test it, **exp1 now has three feature sets**: `enrollment_24` (without the two fields; same as the progress report), `enrollment` (26) and `after_first_semester` (30). `feature_sets()` in exp1 builds them, and `KNOWN_AT_ENROLLMENT` is exported from `common.py`. The 26-feature set stays the main enrollment model. Report §4.2 must give the 24-vs-26 gap and what it means. Where it matters: report §2.5, §3 (new sentences), §4 (Michael's TODO), §4.2 (4×3 table) and §6 ("Changes not in the plan" result TODO); also `train.py` (comment on `KNOWN_AT_ENROLLMENT`).
7. **Progress-report feedback** (grader): *"focus on comparing the same model across both feature sets … consider tuning the classification threshold to improve dropout detection while keeping false positives reasonable … include the dataset, implementation code, and supporting results in your submission."* So **exp1 and exp3 are the top priorities**. exp3's docstring has a suggested threshold rule. The submission zip **must** include `outputs/` (results) as well as the code and data.

## Open items for other owners (from the Dec 10 review)

- **Vikash:** Jack added an "intended use" paragraph to §1.1 (support, not admissions; demographic inputs are not grounds for treating anyone differently). Keep it when expanding the intro. Also: the Martínez paragraph contradicts itself (socioeconomic vs. no economic data) and is missing a word ("just the first ___"). Related Work should refer to §3, which now cites Goren, Rabelo, Vaarma and **Niemi (transfer credits)**, instead of repeating it. Update the OLD RESULTS in §5 (0.848, 0.934, 220/252) after the rerun. Settle the metrics so §6's TA-feedback sentence can match them.
- **Michael:** exp1 now runs **three** feature sets (decision 8); report the 24-vs-26 gap in §4.2. The OLD RESULTS in Figure 1 (images and model names) and the Table 2 top block. Decide on the engineered features (decision 2). exp6 must cover the Course 171 subgroup **and** error rates by Gender, age band, nationality and marital status (the §1.1 intended-use paragraph depends on this check).

## Experiments

The scripts are in [`Student_Risk_ML/experiments/`](../Student_Risk_ML/experiments/README.md), and each one already has its own split loading and output folder. Each script stops at a `NotImplementedError` where the work begins.

| Exp | Script | Progress-report promise | Feeds |
|---|---|---|---|
| 1 | `exp1_controlled_comparison.py` | Same algorithm on both feature sets (+ enrollment 24 vs 26, decision 8) | Impl 4.2, Progress, Error 7.4 |
| 2 | `exp2_hyperparameter_tuning.py` | Tune depth, number of trees and C with cross-validation | Impl 4.1, Table 2 |
| 3 | `exp3_threshold_tuning.py` | Tune the 0.50 cutoff, PR curves | Impl 4.3, Eval, Error 7.1 |
| 4 | `exp4_features_ablation.py` | Zero-grade indicator (+ feature-group ablations, which the rubric asks for) | Features 3.1–3.2, Dataset |
| 5 | `exp5_three_class.py` | 3-class setup, macro-F1, per-class recall | Dataset, Impl 4.4, Eval, Table 1 |
| 6 | `exp6_error_analysis.py` | – (needed for the 20% Error Analysis section) | Error 7.1–7.4 |

| Exp | Owner | Status |
|---|---|---|
| 1 | Michael | Not started (PRIORITY: feedback) |
| 2 | Michael | Not started |
| 3 | Michael | Not started (PRIORITY: feedback) |
| 4 | Michael | Features defined (revised for Course 171); runs TODO |
| 5 | Michael | Split defined; models TODO |
| 6 | Michael | Not started |

**Run order (feedback first):** rerun `train.py` → **exp1** → **exp3** (the two the grader asked for; untuned models are fine if time runs short) → exp4 (decides the engineered features) → exp2 → exp5 → exp6 last, on the final model's predictions.

## How the .tex is marked up

- <span style="color:blue">**[COPIED: ...]**</span> (blue, `\copynote{}`): this text came from the progress report, and the note says which section. Each copied section also has a `% COPIED FROM PROGRESS REPORT` comment block in the source.
- <span style="color:red">**[TODO: ...]**</span> (red, `\todo{}`): work still to do. Most TODOs restate the rubric questions for that section.
- Each section starts with a `% RUBRIC (x%)` comment that restates what the instructions require.
- **Before submitting:** change `\draftnotestrue` to `\draftnotesfalse` near the top of `final_report.tex`, then search for `\todo` to be sure none are left.

## Build

```bash
cd Final_Report
latexmk -pdf final_report.tex
```

The compiled PDF is gitignored. Put new figures in `Final_Report/figures/` and include them with `\includegraphics{name.png}`.

## Submission checklist

- [ ] All `\todo` removed and `\draftnotesfalse` set
- [ ] At least 6 pages of text, not counting figures and tables
- [ ] At least 7 references, at least 5 of them published studies, every one cited in the text
- [ ] Majority baseline and at least one trained baseline reported; our model beats them, or we explain why not
- [ ] Loss function and optimizer described for each model
- [ ] Split sizes and label distributions reported (Table 1)
- [ ] Error Analysis has figures, statistics, examples and future fixes
- [ ] Team Contributions has a specific sentence for every member
- [ ] "Feedback and Plans" section removed (already done in the template)
- [ ] Zip includes **supporting results** (`Student_Risk_ML/outputs/`, including `outputs/experiments/`), as the progress-report feedback asked
- [ ] Zip: `final_report.pdf` + `Student_Risk_ML/` (code, `data/data.csv`, outputs) + `Final_Report/` sources
- [ ] Zip uploaded to A2L
