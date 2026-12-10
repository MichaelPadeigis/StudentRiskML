"""EXP 5: Three-class setup (Dropout / Enrolled / Graduate).

Report sections: Dataset 2.5, Implementation 4.4, Evaluation (Table 1 + results), Progress (item 1)
Progress-report promise: "evaluate a three-class setup with macro-averaged F1
and per-class recall, to show what this exclusion costs."

Split (DECIDED 2026-12-10, implemented in load_three_class below): the binary
split's students stay exactly where they are, and the 794 Enrolled students are
split 80/20 on their own with the same seed. So the 3-class test set is the
binary test set plus 159 Enrolled students, and results can be compared student
by student. Train 3,539 (1,767 G / 1,137 D / 635 E); test 885 (442 / 284 / 159).

Approach:
  - y = df['Target'] (3 labels); X = same feature columns as the chosen timing
  - build_pipeline(...) works for multiclass (LR becomes multinomial)
  - metrics: macro-F1, per-class recall, a 3x3 confusion matrix
  - fill in the 3-class rows of Table 1 (split sizes and label counts)

Output: outputs/experiments/exp5_three_class/
        split_counts.json, results.csv, confusion_matrix_<timing>.png
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from common import RANDOM_STATE, TIMINGS, DATA, build_pipeline, cv_folds, load_split, out_dir, read_dataset

NAME = 'exp5_three_class'
LABELS = {1: 'dropout', 0: 'graduate'}


def load_three_class(timing):
    """Binary split unchanged + Enrolled students split 80/20 separately (see docstring)."""
    X_train, X_test, y_train, y_test = load_split(timing)
    df = read_dataset(DATA)
    enrolled = df.loc[df['Target'] == 'enrolled', X_train.columns].apply(pd.to_numeric, errors='coerce')
    e_train, e_test = train_test_split(enrolled, test_size=0.20, random_state=RANDOM_STATE)
    X_train = pd.concat([X_train, e_train])
    X_test = pd.concat([X_test, e_test])
    y_train = pd.concat([y_train.map(LABELS), pd.Series('enrolled', index=e_train.index)])
    y_test = pd.concat([y_test.map(LABELS), pd.Series('enrolled', index=e_test.index)])
    return X_train, X_test, y_train, y_test


def main():
    out = out_dir(NAME)
    for timing in TIMINGS:
        X_train, X_test, y_train, y_test = load_three_class(timing)
        # TODO: record split counts (y_train.value_counts(), y_test.value_counts())
        # TODO: CV the 4 models with scoring='f1_macro'; fit the best; evaluate on test
        # TODO: classification_report(y_test, pred, output_dict=True) -> results.csv
        # TODO: ConfusionMatrixDisplay -> confusion_matrix_<timing>.png
        raise NotImplementedError('exp5: data is ready (load_three_class); fill in the models')


if __name__ == '__main__':
    main()
