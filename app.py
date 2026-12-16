from threading import Lock

from flask import Flask, render_template, request

from sleepwell.config import LABELS
from sleepwell.data import load_data, validate_prediction
from sleepwell.experiment import NAMES, compare, load_saved, train

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32768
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



@app.route("/", methods=["GET", "POST"])
def index():
    X, _, _, _, audit = load_data()
    selected = request.form.get("model", NAMES[0])
    action = request.form.get("action", "view")
    message = ""
    prediction = None
    if selected not in NAMES or request.form.get("dataset", "sleep") != "sleep":
        return "Unknown model or dataset", 400
    if action == "train":
        if not training.acquire(blocking=False):
            return "Training is in progress. Try again shortly.", 409
        try:
            train(selected)
            message = f"{selected} trained and saved."
        finally:
            training.release()

    rows = []
    current = None
    for name in NAMES:
        saved = load_saved(name, audit["sha256"])
        if saved:
            rows.append(saved["results"])
            if name == selected:
                current = saved
    rows = compare(rows)
    if action == "view" and request.method == "GET" and rows:
        selected = rows[0]["name"]
        current = load_saved(selected, audit["sha256"])
    if not current:
        message = f"Train {selected} to see its results and make predictions."
    elif action == "predict":
        try:
            row = validate_prediction(request.form.to_dict(), audit)
            prediction = LABELS[current["model"].predict(row)[0]]
        except ValueError as error:
            message = str(error)

    bounds = audit["numeric_ranges"]
    numbers = [(key, label, bounds[key]["min"], bounds[key]["max"], step, example)
               for key, label, _, _, step, example in NUMBER_FIELDS]
    return render_template(
        "index.html", audit=audit, labels=LABELS, names=NAMES, selected=selected,
        rows=rows, detail=current["results"] if current else None,
        message=message, prediction=prediction, number_fields=numbers,
        select_fields=SELECT_FIELDS, values=request.form,
        means=X.groupby("BMI Category")["Sleep Duration"].mean().round(2).to_dict()
    )
