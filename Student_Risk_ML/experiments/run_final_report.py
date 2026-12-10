import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import cross_validate, cross_val_predict, cross_val_score

from common import DATA, MODELS, TIMINGS, build_pipeline, cv_folds, out_dir, read_dataset, save_json
from exp1_controlled_comparison import feature_sets
from exp4_features_ablation import FEATURE_GROUPS, add_engineered
from exp5_three_class import load_three_class


SEMESTER = 'Curricular units 1st sem '
LABELS = ['dropout', 'enrolled', 'graduate']


def pipeline(name, features, probabilities=False):
    model = build_pipeline(name, features)
    if name == 'svm' and not probabilities:
        model.set_params(model__probability=False)
    return model


def binary_metrics(actual, probability, cutoff):
    predicted = probability >= cutoff
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        'cutoff': cutoff, 'roc_auc': roc_auc_score(actual, probability),
        'accuracy': accuracy_score(actual, predicted),
        'precision': precision_score(actual, predicted, zero_division=0),
        'recall': recall_score(actual, predicted, zero_division=0),
        'f1': f1_score(actual, predicted, zero_division=0),
        'true_negative': tn, 'false_positive': fp,
        'false_negative': fn, 'true_positive': tp,
    }


def compare_binary():
    results, cutoffs, predictions = [], [], {}
    for timing, train, test, y_train, y_test in feature_sets():
        print(f'Comparing models for {timing}', flush=True)
        baseline = binary_metrics(y_test, np.zeros(len(y_test)), 0.5)
        results.append(dict(baseline, timing=timing, model='majority', features=train.shape[1], selected=False))
        candidates = []
        for name in MODELS:
            scores = cross_val_score(pipeline(name, train), train, y_train, cv=cv_folds(), scoring='roc_auc')
            fitted = pipeline(name, train, probabilities=True).fit(train, y_train)
            probability = fitted.predict_proba(test)[:, 1]
            candidates.append((name, scores.mean(), probability))
        winner, _, probability = max(candidates, key=lambda candidate: candidate[1])
        for name, score, scores_test in candidates:
            metrics = binary_metrics(y_test, scores_test, 0.5)
            results.append(dict(metrics, timing=timing, model=name, features=train.shape[1],
                                cv_roc_auc=score, selected=name == winner))
        records = test.copy()
        records['actual_dropout'] = y_test
        records['dropout_probability'] = probability
        records['predicted_dropout'] = probability >= 0.5
        predictions[timing] = records
        if timing == 'enrollment_24':
            continue
        oof = cross_val_predict(pipeline(winner, train, probabilities=True), train, y_train,
                                cv=cv_folds(), method='predict_proba')[:, 1]
        standard_precision = precision_score(y_train, oof >= 0.5, zero_division=0)
        precision, _, thresholds = precision_recall_curve(y_train, oof)
        cutoff = min(0.5, thresholds[precision[:-1] >= standard_precision - 0.05].min())
        for threshold in [0.5, cutoff]:
            metrics = binary_metrics(y_test, probability, threshold)
            cutoffs.append(dict(metrics, timing=timing, model=winner,
                                oof_precision=precision_score(y_train, oof >= threshold, zero_division=0)))
    return results, cutoffs, predictions


def compare_features():
    train, _, y_train, _ = next(row[1:] for row in feature_sets() if row[0] == 'after_first_semester')
    variants = {'raw': train, 'engineered': add_engineered(train)}
    for group, columns in FEATURE_GROUPS.items():
        if group == 'engineered':
            continue
        if isinstance(columns, str):
            columns = train.columns[train.columns.str.startswith(columns.split(':', 1)[1])]
        variants[f'without_{group}'] = train.drop(columns=columns)
    rows = []
    for name, features in variants.items():
        scores = cross_validate(pipeline('svm', features), features, y_train,
                                cv=cv_folds(), scoring=['roc_auc', 'f1'])
        rows.append({'variant': name, 'cv_roc_auc': scores['test_roc_auc'].mean(),
                     'cv_f1': scores['test_f1'].mean()})
    return rows


def compare_three_class():
    rows, matrices = [], {}
    for timing in TIMINGS:
        train, test, y_train, y_test = load_three_class(timing)
        scores = {
            name: cross_val_score(pipeline(name, train), train, y_train, cv=cv_folds(), scoring='f1_macro').mean()
            for name in MODELS
        }
        winner = max(scores, key=scores.get)
        predicted = pipeline(winner, train).fit(train, y_train).predict(test)
        matrix = confusion_matrix(y_test, predicted, labels=LABELS)
        matrices[timing] = matrix
        for name, score in scores.items():
            rows.append({
                'timing': timing, 'model': name, 'selected': name == winner, 'cv_macro_f1': score,
                'test_macro_f1': f1_score(y_test, predicted, average='macro') if name == winner else None,
                'train_rows': len(train), 'test_rows': len(test),
            })
    return rows, matrices


def analyze_errors(predictions, output):
    enrollment = predictions['enrollment']
    semester = predictions['after_first_semester'].reindex(enrollment.index)
    pd.testing.assert_series_equal(enrollment['actual_dropout'], semester['actual_dropout'])
    groups = {
        'gender': semester['Gender'],
        'age': pd.cut(semester['Age at enrollment'], [0, 20, 25, 30, np.inf],
                      labels=['20 or younger', '21 to 25', '26 to 30', 'over 30']),
        'nationality': semester['Nacionality'].astype(str).where(semester['Nacionality'].eq(1), 'other'),
        'marital_status': semester['Marital status'].astype(str).where(
            semester['Marital status'].isin([1, 2]), 'other'),
        'course': semester['Course'],
        'no_units_recorded': semester[SEMESTER + '(enrolled)'].eq(0),
        'zero_grade': semester[SEMESTER + '(grade)'].eq(0),
        'scholarship': semester['Scholarship holder'],
        'tuition_up_to_date': semester['Tuition fees up to date'],
        'debtor': semester['Debtor'],
    }
    subgroup_rows = []
    for timing, records in [('enrollment', enrollment), ('after_first_semester', semester)]:
        actual = records['actual_dropout'].astype(bool)
        predicted = records['predicted_dropout']
        errors = pd.DataFrame({'dropouts': actual, 'graduates': ~actual,
                               'missed': actual & ~predicted, 'false_flags': ~actual & predicted})
        cases = records.loc[actual.ne(predicted)].copy()
        cases['absolute_error'] = (cases['actual_dropout'] - cases['dropout_probability']).abs()
        cases.sort_values('absolute_error', ascending=False).groupby('actual_dropout').head(5).to_csv(
            output / f'{timing}_confident_errors.csv', index_label='dataset_row')
        for name, group in groups.items():
            for value, counts in errors.groupby(group, observed=True).sum().iterrows():
                subgroup_rows.append(dict(counts, timing=timing, subgroup=name, value=value))
    subgroups = pd.DataFrame(subgroup_rows)
    subgroups['false_negative_rate'] = subgroups['missed'] / subgroups['dropouts'].replace(0, np.nan)
    subgroups['false_positive_rate'] = subgroups['false_flags'] / subgroups['graduates'].replace(0, np.nan)
    subgroups.to_csv(output / 'subgroup_errors.csv', index=False)
    paired = pd.DataFrame({
        'actual_dropout': semester['actual_dropout'],
        'enrollment_flag': enrollment['predicted_dropout'],
        'semester_flag': semester['predicted_dropout'],
        'units_approved': semester[SEMESTER + '(approved)'],
    })
    paired['zero_approvals'] = paired['units_approved'].eq(0)
    paired.groupby(['actual_dropout', 'enrollment_flag', 'semester_flag']).agg(
        students=('units_approved', 'size'), zero_approvals=('zero_approvals', 'sum'),
        median_approvals=('units_approved', 'median'),
    ).reset_index().to_csv(output / 'paired_errors.csv', index=False)


def main():
    output = out_dir('final_report')
    print(f'Writing report results to {output}', flush=True)
    binary, cutoffs, predictions = compare_binary()
    pd.DataFrame(binary).to_csv(output / 'binary_model_comparison.csv', index=False)
    pd.DataFrame(cutoffs).to_csv(output / 'decision_cutoffs.csv', index=False)
    for timing, records in predictions.items():
        records.to_csv(output / f'{timing}_predictions.csv', index_label='dataset_row')
    analyze_errors(predictions, output)
    pd.DataFrame(compare_features()).to_csv(output / 'feature_ablation.csv', index=False)
    three_class, matrices = compare_three_class()
    pd.DataFrame(three_class).to_csv(output / 'three_class_comparison.csv', index=False)
    for timing, matrix in matrices.items():
        pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
            output / f'{timing}_three_class_confusion.csv', index_label='actual')
    data = read_dataset(DATA)
    zero_activity = [f'Curricular units {term} sem ({field})'
                     for term in ['1st', '2nd'] for field in ['enrolled', 'evaluations']]
    subset = data.loc[data[zero_activity].eq(0).all(axis=1)]
    subset.groupby(['Course', 'Target']).size().reset_index(name='students').to_csv(
        output / 'zero_activity_counts.csv', index=False)
    save_json(output / 'environment.json',
              {'python': platform.python_version(), 'scikit_learn': sklearn.__version__, 'pandas': pd.__version__})


if __name__ == '__main__':
    main()
