# Data card

- Dataset: Sleep Health and Lifestyle Dataset.
- Publisher page: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset
- Download: publisher's public Kaggle dataset API; exact URL and SHA-256 in `provenance.json`.
- Observed file: 374 records, 13 original columns. The CSV is bundled for reproducibility.
- Target: Sleep Disorder — `None` (219), `Insomnia` (77), `Sleep Apnea` (78).
- Predictors: demographics, occupation, sleep duration/quality, activity, stress, BMI category, blood pressure, heart rate and daily steps.
- Person ID is an identifier and is never supplied to a model.
- Normalization creates 12 predictors: split blood pressure into two numeric columns; merge `Normal Weight` into `Normal`.
- Audit: 109 unique normalized predictor profiles, 265 rows beyond their first occurrence, 22 profiles with conflicting target labels. We retain these rows and keep identical profiles together during splitting.
- The original `None` string is a class, not a missing target. Missing predictors are imputed only within training pipelines.

This download does not establish that the records represent a clinical sample. Treat this as educational data with unverified clinical provenance. Do not infer causal effects or deploy the result for diagnosis. Check the publisher's current license and attribution terms before redistributing beyond the course.

The source CSV is retained unchanged. `scripts/download_data.py` verifies the expected fields and records a content hash; report results refer to that exact hash.
