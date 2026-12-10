"""EXP 4: Engineered features (zero-grade indicator) and feature-group ablations.

Report sections: Features 3.1 + 3.2, Dataset 2.3 + 2.5, Progress (item 4), Error Analysis 7.3
Progress-report promise: "add an indicator for semesters with zero approved
units, so that a 0 is not read as an extremely low grade."
Rubric: "ablations ... include one feature at a time so you can tell what
feature is contributing more to the performance."

DATA ANOMALY (found 2026-12-10, see report Section 2.3): 180 students, all in
Course 171, have 0 units enrolled and 0 evaluations in BOTH semesters, so their
grade, approved and other counts are all 0. Their outcomes are close to a coin
flip (77 dropout / 75 graduate / 28 enrolled), so this is missing curricular
data, not failure. They make up 180 of the 718 first-semester zero grades.
Without them, 91.6% of zero-grade students drop out (79% with them).

Part A - engineered features (after_first_semester only). DECIDED 2026-12-10,
  defined in add_engineered() below (the report's Section 3.1 describes these):
  - sem1_no_units_recorded = enrolled == 0 (the 180 Course-171 students). Lets
                             the model tell missing data apart from failure.
  - sem1_zero_approved     = approved == 0 AND enrolled > 0: the student took
                             units and passed none. In this data grade == 0
                             exactly when approved == 0.
  - sem1_pass_rate         = approved / enrolled. NaN when enrolled == 0.
  - sem1_exam_success      = approved / evaluations. NaN when evaluations == 0
                             (180 no-data students + 169 who sat no exams).
  NaNs are filled by the pipeline's median imputer, which is fitted on the
  training folds only, so nothing about the test set leaks. The two flags carry
  the "why is it missing" information.
  Compare CV + test ROC-AUC/F1 with and without them, same model.
  WHETHER THE FINAL MODEL USES THESE depends on this result: report Sections
  3.1 and 4 say so, and Table 2 must state it.

Part B - feature-group ablation:
  Drop one group from FEATURE_GROUPS at a time (leave-one-group-out) and
  record the drop in CV ROC-AUC. Optionally also run each group alone.
  The 'engineered' group only applies when Part A keeps the features.

Output: outputs/experiments/exp4_features_ablation/
        engineered.csv    with vs without engineered features
        ablation.csv      one row per removed group
"""
from common import build_pipeline, cv_folds, load_split, out_dir

NAME = 'exp4_features_ablation'

# Matches Table 1 in the report (column names checked against data.csv).
FEATURE_GROUPS = {
    'demographic': ['Gender', 'Age at enrollment', 'Nacionality', 'Displaced',
                    'Marital status', 'International', 'Educational special needs'],
    'socioeconomic': ["Mother's qualification", "Father's qualification",
                      "Mother's occupation", "Father's occupation",
                      'Debtor', 'Tuition fees up to date', 'Scholarship holder'],
    'admission': ['Course', 'Application mode', 'Application order',
                  'Daytime/evening attendance', 'Previous qualification',
                  'Previous qualification (grade)', 'Admission grade'],
    'academic_sem1': 'startswith:Curricular units 1st sem',
    'macroeconomic': ['Unemployment rate', 'Inflation rate', 'GDP'],
    'engineered': ['sem1_no_units_recorded', 'sem1_zero_approved',
                   'sem1_pass_rate', 'sem1_exam_success'],
}


def add_engineered(X):
    """Return a copy of X with engineered columns added. Apply to train and test alike."""
    X = X.copy()
    s = 'Curricular units 1st sem '
    approved, enrolled, evaluations = X[s + '(approved)'], X[s + '(enrolled)'], X[s + '(evaluations)']
    X['sem1_no_units_recorded'] = (enrolled == 0).astype(int)
    X['sem1_zero_approved'] = ((approved == 0) & (enrolled > 0)).astype(int)
    X['sem1_pass_rate'] = approved / enrolled.where(enrolled > 0)          # NaN -> imputed in pipeline
    X['sem1_exam_success'] = approved / evaluations.where(evaluations > 0)  # NaN -> imputed in pipeline
    return X


def main():
    out = out_dir(NAME)
    X_train, X_test, y_train, y_test = load_split('after_first_semester')
    # TODO Part A: CV (cross_validate, cv=cv_folds(), scoring roc_auc/f1) with and without add_engineered
    # TODO Part B: for each group, drop its columns, rebuild the pipeline with
    #              build_pipeline(name, X_reduced) (it picks categorical columns automatically),
    #              and record the CV score
    raise NotImplementedError('exp4: fill in engineered features + ablation')


if __name__ == '__main__':
    main()
