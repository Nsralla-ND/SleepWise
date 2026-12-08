# Sleepwell

Sleepwell is a machine learning project that compares models for predicting sleep disorder categories from sleep and lifestyle data.

## Set up the project

Use Python 3.12. From the repository root, run these commands in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -c "from sleepwell.config import TARGET, LABELS; print(TARGET, LABELS)"
```

The last command checks that the project imports correctly and prints the target column and its three categories. Dataset loading, model training, and the prediction website will be added as those pieces are ready.
