from threading import Lock
from secrets import token_bytes
from flask import send_file
from sleepwell.config import DATA_PATH
from sleepwell.uploads import active_upload, read_upload
from sleepwell.experiment import fit_model

from flask import Flask, render_template, request

from sleepwell.config import LABELS
from sleepwell.data import load_data, validate_prediction
from sleepwell.experiment import NAMES, compare, load_saved, train

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1_100_000
app.secret_key = token_bytes(32)
training = Lock()
# Field names match the columns expected by the preprocessing pipeline.
NUMBER_FIELDS = (
    ("Age", "Age (years)", 18, 120, 1, 27),
    ("Sleep Duration", "Sleep duration (hours)", 0, 24, 0.1, 6.1),
    ("Quality of Sleep", "Sleep quality (1–10)", 1, 10, 1, 6),
    ("Physical Activity Level", "Physical activity (minutes per day)", 0, 1440, 1, 42),
    ("Stress Level", "Stress level (1–10)", 1, 10, 1, 6),
    ("Heart Rate", "Heart rate (beats per minute)", 1, None, 1, 77),
    ("Daily Steps", "Daily steps", 0, None, 1, 4200),
    ("Systolic", "Systolic blood pressure (mmHg)", 1, None, 1, 126),
    ("Diastolic", "Diastolic blood pressure (mmHg)", 1, None, 1, 83),
)

SELECT_FIELDS = (
    ("Gender", ("Female", "Male"), "Male"),
    (
        "Occupation",
        ("Accountant", "Doctor", "Engineer", "Lawyer", "Manager", "Nurse",
         "Sales Representative", "Salesperson", "Scientist", "Software Engineer", "Teacher"),
        "Software Engineer",
    ),
    ("BMI Category", ("Normal", "Obese", "Overweight"), "Overweight"),
)



@app.get("/example.csv")
def example():
    return send_file(DATA_PATH, as_attachment=True)


@app.errorhandler(413)
def too_large(error):
    return "Upload too large. Go back and select a CSV under 1 MB.", 413


@app.route("/", methods=["GET", "POST"])
def index():
    selected = request.form.get("model", NAMES[0])
    action = request.form.get("action", "view")
    if selected not in NAMES or request.form.get("dataset", "sleep") not in ("sleep", "upload"):
        return "Unknown model or dataset", 400
    error = ""
    message = ""
    prediction = None
    if action == "upload":
        try:
            active_upload(read_upload(request.files.get("csv")))
        except (ValueError, OverflowError) as exc:
            error = str(exc)[:200]
    elif action == "reset":
        active_upload(clear=True)

    active = active_upload()
    data, models = active if active else (load_data(), {})
    X, _, _, _, audit = data
    # Reject stale forms after a reset, replacement or server restart.
    token = audit["sha256"] if active else "sleep"
    if action in ("train", "load", "predict") and request.form.get("source", "sleep") != token:
        return "Dataset changed or expired. Reopen SleepWise and select your dataset again.", 409
    if action == "train":
        if not training.acquire(blocking=False):
            return "Training is in progress. Try again shortly.", 409
        try:
            if active:
                models[selected] = fit_model(selected, data)
            else:
                train(selected)
            message = f"{selected} trained and saved."
        finally:
            training.release()

    def get_model(name):
        return models.get(name) if active else load_saved(name, audit["sha256"])

    rows = compare([saved["results"] for name in NAMES if (saved := get_model(name))])
    if action in ("view", "reset") and rows:
        selected = rows[0]["name"]
    current = get_model(selected)
    if not current:
        message = f"Train {selected} to see its results and make predictions."
    elif action == "predict":
        try:
            row = validate_prediction(request.form.to_dict(), audit)
            prediction = LABELS[current["model"].predict(row)[0]]
        except ValueError as exc:
            message = str(exc)

    bounds = audit["numeric_ranges"]
    sample = X.iloc[0].fillna(X.median(numeric_only=True))
    numbers = [(key, label, bounds[key]["min"], bounds[key]["max"],
                "any" if active else step, sample[key] if active else example)
               for key, label, _, _, step, example in NUMBER_FIELDS]
    choices = [(key, options, sample[key] if sample[key] in options else options[0])
               for key, options in audit["categories"].items()]
    return render_template(
        "index.html", audit=audit, labels=LABELS, names=NAMES, selected=selected,
        rows=rows, detail=current["results"] if current else None,
        message=message, prediction=prediction, number_fields=numbers,
        select_fields=choices if active else SELECT_FIELDS, values=request.form,
        uploaded=bool(active), source=token, upload_error=error,
        means=X.groupby("BMI Category")["Sleep Duration"].mean().round(2).to_dict()
    ), 400 if error else 200
