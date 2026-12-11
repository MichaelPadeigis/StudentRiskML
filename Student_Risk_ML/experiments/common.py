"""Shared helpers for the final-report experiments.

Every experiment reuses train.py so that the split, preprocessing and seed
match the progress report exactly. Do not create a new split anywhere else,
or the results stop being comparable with Table 2 of the report.

Run experiments from the Student_Risk_ML folder, e.g.
    .venv\\Scripts\\python.exe experiments\\run_final_report.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]          # Student_Risk_ML/
sys.path.insert(0, str(ROOT))

from train import (  # noqa: E402  (import after sys.path change)
    KNOWN_AT_ENROLLMENT, RANDOM_STATE, TIMINGS, build_pipeline, read_dataset, select_data,
)

DATA = ROOT / 'data' / 'data.csv'
OUT = ROOT / 'outputs' / 'experiments'
MODELS = ['logistic_regression', 'decision_tree', 'random_forest', 'svm']


def load_split(timing='enrollment'):
    """Return X_train, X_test, y_train, y_test using the progress-report split."""
    X, y = select_data(read_dataset(DATA), timing)
    return train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)


def cv_folds():
    """The same 5-fold stratified CV used in train.py."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def out_dir(name):
    """outputs/experiments/<name>/, created if missing."""
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding='utf-8')


# ---------------------------------------------------------------------------
# Data helpers for run_final_report.py (moved here from the exp1/exp4/exp5
# stubs on 2026-12-10; behaviour unchanged).
# ---------------------------------------------------------------------------
BINARY_LABELS = {1: 'dropout', 0: 'graduate'}

def feature_sets():
    """Yield (name, X_train, X_test, y_train, y_test) for the three sets above."""
    X_train, X_test, y_train, y_test = load_split('enrollment')
    yield 'enrollment_24', X_train.drop(columns=KNOWN_AT_ENROLLMENT), X_test.drop(columns=KNOWN_AT_ENROLLMENT), y_train, y_test
    yield 'enrollment', X_train, X_test, y_train, y_test
    yield ('after_first_semester', *load_split('after_first_semester'))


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


def load_three_class(timing):
    """Binary split unchanged + Enrolled students split 80/20 separately (see docstring)."""
    X_train, X_test, y_train, y_test = load_split(timing)
    df = read_dataset(DATA)
    enrolled = df.loc[df['Target'] == 'enrolled', X_train.columns].apply(pd.to_numeric, errors='coerce')
    e_train, e_test = train_test_split(enrolled, test_size=0.20, random_state=RANDOM_STATE)
    X_train = pd.concat([X_train, e_train])
    X_test = pd.concat([X_test, e_test])
    y_train = pd.concat([y_train.map(BINARY_LABELS), pd.Series('enrolled', index=e_train.index)])
    y_test = pd.concat([y_test.map(BINARY_LABELS), pd.Series('enrolled', index=e_test.index)])
    return X_train, X_test, y_train, y_test


__all__ = [
    'KNOWN_AT_ENROLLMENT', 'RANDOM_STATE', 'TIMINGS', 'MODELS', 'DATA', 'build_pipeline', 'read_dataset',
    'select_data', 'load_split', 'cv_folds', 'out_dir', 'save_json',
    'feature_sets', 'FEATURE_GROUPS', 'add_engineered', 'load_three_class',
]
