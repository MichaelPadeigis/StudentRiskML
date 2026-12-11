# Final-report experiments

| Script | What it does | Writes to | Report sections |
|---|---|---|---|
| `run_final_report.py` | All four models on the 24-, 26- and 30-feature sets; cutoff tuning; engineered features and group ablation; three-class model; error analysis (paired errors, confident errors, subgroups, Course 171) | `outputs/resultsfinal/` (see the handoff note on the folder name) | 3.1–3.2, 4.1–4.2, 4.4–4.5, 5, 7 |
| `exp2_hyperparameter_tuning.py` | Grid search on the training folds; original vs. tuned selected models | `outputs/experiments/exp2_hyperparameter_tuning/` | 4.3, Table of results in 5 |
| `common.py` | Shared split, CV folds, feature sets, engineered features, three-class split | – | – |

Both scripts reuse `train.py` through `common.py`: the same 80/20 split, seed 42 and 5-fold stratified CV as the progress report. Every choice (model, settings, cutoff, features) is made on the training folds, and the test set is scored once.

Run them from the `Student_Risk_ML` folder:

```powershell
.\.venv\Scripts\python.exe experiments\run_final_report.py
.\.venv\Scripts\python.exe experiments\exp2_hyperparameter_tuning.py
```

The earlier `exp1`, `exp3`–`exp6` stubs were folded into `run_final_report.py` and `common.py` on Dec 10.
