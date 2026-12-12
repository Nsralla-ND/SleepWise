from flask import Flask, render_template

app = Flask(__name__)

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


@app.get("/")
def index():
    return render_template(
        "index.html", number_fields=NUMBER_FIELDS, select_fields=SELECT_FIELDS
    )
