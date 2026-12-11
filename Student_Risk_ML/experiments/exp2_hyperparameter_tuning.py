import platform

import pandas as pd
import sklearn
from joblib import parallel_backend
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from threadpoolctl import threadpool_limits

from common import MODELS, TIMINGS, build_pipeline, cv_folds, load_split, out_dir, save_json

NAME = 'exp2_hyperparameter_tuning'

GRIDS = {
    'logistic_regression': {'model__C': [0.01, 0.1, 1, 10]},
    'decision_tree': {'model__max_depth': [3, 5, 7, 10, None],
                      'model__min_samples_leaf': [1, 5, 15, 30]},
    'random_forest': {'model__n_estimators': [200, 500],
                      'model__max_depth': [None, 10, 20],
                      'model__max_features': ['sqrt', 0.5]},
    'svm': {'model__C': [0.1, 1, 10], 'model__gamma': ['scale', 0.01, 0.1]},
}


def compare_on_training(timing, X_train, y_train, out):
    rows, best_params = [], {}
    for name in MODELS:
        print(f'{timing}: tuning {name}', flush=True)
        pipe = build_pipeline(name, X_train)
        if name == 'svm':
            pipe.set_params(model__probability=False)
        if name == 'random_forest':
            pipe.set_params(model__n_jobs=1)
        fixed = cross_val_score(pipe, X_train, y_train, cv=cv_folds(), scoring='roc_auc', n_jobs=4)
        search = GridSearchCV(pipe, GRIDS[name], cv=cv_folds(), scoring='roc_auc',
                              n_jobs=4, refit=False, error_score='raise')
        search.fit(X_train, y_train)
        best_params[name] = {key.removeprefix('model__'): value for key, value in search.best_params_.items()}
        rows.append({
            'timing': timing, 'features': X_train.shape[1], 'model': name,
            'fixed_cv_roc_auc': fixed.mean(), 'fixed_cv_std': fixed.std(),
            'tuned_cv_roc_auc': search.best_score_,
            'tuned_cv_std': search.cv_results_['std_test_score'][search.best_index_],
            'cv_change': search.best_score_ - fixed.mean(),
        })
        pd.DataFrame(search.cv_results_).to_csv(out / f'{timing}_{name}_grid.csv', index=False)
    return rows, best_params


def evaluate_selected(timing, setting, rows, best_params, split, out):
    X_train, X_test, y_train, y_test = split
    cv_column = f'{setting}_cv_roc_auc'
    selected = max(rows, key=lambda row: row[cv_column])
    name = selected['model']
    pipe = build_pipeline(name, X_train)
    if setting == 'tuned':
        pipe.set_params(**{f'model__{key}': value for key, value in best_params[name].items()})
    probability = pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    prediction = probability >= 0.5
    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    stem = f'{timing}_{setting}'
    pd.DataFrame({'actual_dropout': y_test, 'dropout_probability': probability,
                  'predicted_dropout': prediction.astype(int)}).to_csv(
        out / f'{stem}_predictions.csv', index_label='dataset_row')
    display = ConfusionMatrixDisplay(matrix, display_labels=['Graduate', 'Dropout'])
    display.plot(cmap='Blues', colorbar=False)
    display.ax_.set_title(f'Test confusion matrix at cutoff 0.50 ({setting} settings)')
    display.figure_.savefig(out / f'{stem}_confusion_matrix.png', dpi=160, bbox_inches='tight')
    display.figure_.clear()
    return {
        'timing': timing, 'features': X_train.shape[1], 'setting': setting, 'model': name,
        'cv_roc_auc': selected[cv_column], 'test_roc_auc': roc_auc_score(y_test, probability),
        'test_accuracy': accuracy_score(y_test, prediction),
        'test_precision': precision_score(y_test, prediction, zero_division=0),
        'test_recall': recall_score(y_test, prediction, zero_division=0),
        'test_f1': f1_score(y_test, prediction, zero_division=0),
        'true_negative': tn, 'false_positive': fp, 'false_negative': fn, 'true_positive': tp,
    }


def main():
    out = out_dir(NAME)
    comparisons, selected_results, parameters = [], [], {}
    with parallel_backend('threading'), threadpool_limits(limits=1):
        for timing in TIMINGS:
            split = load_split(timing)
            X_train, _, y_train, _ = split
            rows, best_params = compare_on_training(timing, X_train, y_train, out)
            comparisons.extend(rows)
            parameters[timing] = best_params
            for setting in ['fixed', 'tuned']:
                selected_results.append(evaluate_selected(timing, setting, rows, best_params, split, out))
    pd.DataFrame(comparisons).to_csv(out / 'results.csv', index=False)
    pd.DataFrame(selected_results).to_csv(out / 'selected_test_results.csv', index=False)
    save_json(out / 'best_params.json', parameters)
    save_json(out / 'environment.json',
              {'python': platform.python_version(), 'scikit_learn': sklearn.__version__, 'pandas': pd.__version__})
    print(f'Saved results to {out}', flush=True)


if __name__ == '__main__':
    main()
