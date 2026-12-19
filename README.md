# SleepWise

Compare five classifiers for No disorder, Insomnia and Sleep Apnea on the bundled [Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset). This coursework uses recorded labels and cannot establish a diagnosis.

## Live Application

[Launch SleepWise](https://sleepwise-q375.onrender.com/)

## Run locally

From the repository root with Python 3.12, create and activate a virtual environment. On Windows PowerShell run

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1

On macOS or Linux run

    python3.12 -m venv .venv
    source .venv/bin/activate

Then run

    python -m pip install -r requirements.txt
    python -m sleepwell.analysis
    python -m sleepwell.experiment
    python -m flask --app app run

Open http://127.0.0.1:5000/ and choose the Sleep Health and Lifestyle dataset. Select a model and load it to inspect its confusion matrix, one-vs-rest ROC curves and training permutation importance. Edit the form to make a prediction. Train and save reruns the selected grid only. To begin without saved models, skip the experiment command and train each from the page.

The experiment command regenerates reports/comparison.json and five local joblib files. Start the app again to reuse saved models without training. Only load artifacts produced locally by this project. Regenerate after changing the data, model code or dependencies. A different CSV hash invalidates the saved models. The checked-in PDF, slides, demo and screenshots describe the recorded experiment and are static.

## Method and code map

- sleepwell/data.py reads the bundled CSV under data/data, excludes Person ID, preserves None as a class and splits blood pressure. reports/data_profile.json and reports/descriptive_statistics.csv contain the audit.
- sleepwell/protocol.py reserves a stratified 30% holdout with seed 42 and creates five stratified folds on the 261 training rows. sleepwell/preprocessing.py fits imputation, scaling and encoding inside every pipeline.
- sleepwell/models/course.py defines Gaussian Naive Bayes, Decision Tree, Random Forest, XGBoost and SVM. sleepwell/experiment.py uses the same folds to tune them by macro F1, reports CV accuracy and F1 with population standard deviations, then evaluates each tuned model on 113 test rows. Integer labels follow config.LABELS.
- The leaderboard ranks CV macro F1. Test precision, recall, F1 and one-vs-rest AUC are macro averages. GridSearchCV refits the winner for each model type. Its selected CV estimates can be optimistic. Do not tune against the test scores.
- SVM led validation (0.863 macro F1). XGBoost had the highest test macro F1 (0.910). Sixty profiles appear in both partitions. For a separate robustness analysis, split.py retains the group-disjoint split. The earlier logistic specification and majority baseline are reference experiments outside the five-model comparison.
- app.py loads trusted server-side artifacts, validates form values and predicts. templates/index.html renders the charts and comparison. Training permutation scores measure how much the fitted classifier relies on a feature, not its causal effect.

## Verification and deployment

Run python -m pytest -q to check the split and the training, loading and prediction workflow for every classifier. Tests use temporary model storage.

Build the Dockerfile with docker build -t sleepwise . and run docker run --rm -p 7860:7860 sleepwise. The image trains the models at build time and serves the Flask app with Waitress on port 7860. For a hosted Docker service, use the repository root and target port 7860. Storage on ephemeral hosts resets to the built models on restart. Verify the public URL, then include it in the submission.

## Presentation materials

- [Technical report](reports/SleepWise_Report.pdf)
- [PowerPoint](reports/SleepWise.pptx)
- [Short captioned demo](reports/SleepWise_Demo.mp4)
- [App screenshots](reports/screenshots)
- [Detailed scores, grids selected and curve coordinates](reports/comparison.json)

## Compare models on another sleep CSV

In Compare models, open Upload a sleep CSV and download the example to see the exact
13 headers. Use de-identified coursework data only. Select a UTF-8 comma-separated
file and click Use CSV. Include unique Person IDs, pressure like 120/80 and at least
eight rows for each target (None or No disorder, Insomnia, Sleep Apnea). The limit
is 1 MB, 3,000 rows, 100 characters per field and 50 values per categorical column.

Choose a model and click Train and save. Repeat to compare more models on this file.
Load saved model and Predict category use only the active dataset. The built-in
models and reports are unchanged. The published scores refer to the built-in CSV.

The app deletes its temporary CSV after parsing. Uploaded predictors, labels and
fitted models are cached in memory for this browser on a single server process.
Replacing the CSV or using Clear CSV removes the previous entry. Restarting the
process clears all uploads. Entries expire after an hour of inactivity on the next
cache access and the oldest entry is evicted above 12 sessions. Use a single
process as in the included Waitress command. Do not use real patient data.
