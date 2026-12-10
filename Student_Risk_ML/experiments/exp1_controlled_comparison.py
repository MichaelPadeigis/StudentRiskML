"""EXP 1: Controlled comparison of feature sets.

Report sections: Implementation 4.2, Features 3 (registration-fields test),
                 Progress (item 1 + "Changes not in the plan"), Error Analysis 7.4
Progress-report promise: "train the same algorithm on both feature sets to
isolate the effect of first-semester data."

PRIORITY: the progress-report feedback named this as the main thing to focus on
("comparing the same model across both feature sets").

Why: the progress report compared LR at enrollment with an SVM after
semester 1, so the gain mixes up two changes (more data AND a different model).

THREE feature sets (DECIDED 2026-12-10, "option 2"):
  - enrollment_24  : enrollment set WITHOUT the two registration fields in
                     train.KNOWN_AT_ENROLLMENT (= the progress-report set).
  - enrollment     : the current 26-feature enrollment set.
  - after_first_semester : 30 features.
  enrollment_24 vs enrollment tests our assumption that 1st-sem units
  credited/enrolled are known at registration. The dataset's own documentation
  lists them under "Academic data at the end of 1st semester", so we report
  both: a small gap means the choice doesn't matter; a large gap means the
  26-feature result should be read with that caveat.

Output: outputs/experiments/exp1_controlled_comparison/results.csv
        one row per (feature_set, model) with n_features, test ROC-AUC,
        recall, precision, F1, accuracy (+ CV ROC-AUC if time allows).
"""
from common import KNOWN_AT_ENROLLMENT, MODELS, build_pipeline, load_split, out_dir

NAME = 'exp1_controlled_comparison'


def feature_sets():
    """Yield (name, X_train, X_test, y_train, y_test) for the three sets above."""
    X_train, X_test, y_train, y_test = load_split('enrollment')
    yield 'enrollment_24', X_train.drop(columns=KNOWN_AT_ENROLLMENT), X_test.drop(columns=KNOWN_AT_ENROLLMENT), y_train, y_test
    yield 'enrollment', X_train, X_test, y_train, y_test
    yield ('after_first_semester', *load_split('after_first_semester'))


def main():
    out = out_dir(NAME)
    rows = []
    for set_name, X_train, X_test, y_train, y_test in feature_sets():
        for model_name in MODELS:
            model = build_pipeline(model_name, X_train)
            # TODO: model.fit(X_train, y_train)
            # TODO: probability = model.predict_proba(X_test)[:, 1]; prediction = probability >= 0.5
            # TODO: append a dict with set_name, len(X_train.columns), model, roc_auc,
            #       recall, precision, f1, accuracy (copy the metric calls from train.py train_one)
            raise NotImplementedError('exp1: fill in fit/evaluate')
    # TODO: pd.DataFrame(rows).to_csv(out / 'results.csv', index=False)
    # TODO (optional): pivot to a 4x3 table and/or bar chart -> Final_Report/figures/


if __name__ == '__main__':
    main()
