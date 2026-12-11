# Verification

`verify_project.py` checks that the submitted code and saved models work together. Last run on Python 3.13.2 with the pinned packages in `requirements-lock.txt`:

- `pip check` found no dependency conflicts.
- All 5 unit tests in `test_pipeline.py` passed.
- Both saved models reproduce their recorded test predictions and metrics:
  - enrollment: logistic regression, 26 features, test ROC-AUC 0.861, accuracy 78.0%
  - after first semester: SVM, 30 features, test ROC-AUC 0.956, accuracy 91.3%
- The dashboard (`app.py`) ran for both prediction times, and the Streamlit server started and responded locally.

Full output: `outputs/verification.json`. To rerun, from this folder with the project environment active:

```powershell
.\.venv\Scripts\python.exe verify_project.py
```
