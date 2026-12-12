"""Deterministic parsing. Learned transformations belong inside CV pipelines."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_PATH, CATEGORICAL, NUMERIC, FEATURES, TARGET, LABELS

def load_data(path=DATA_PATH):
    # 'None' is a real target class, not a pandas missing-value marker.
    raw = pd.read_csv(path, keep_default_na=False)
    required = {'Person ID', TARGET, 'Blood Pressure', *CATEGORICAL, *NUMERIC[:-2]}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if raw.empty or raw['Person ID'].duplicated().any():
        raise ValueError('Dataset must be nonempty and Person ID must be unique.')
    frame = raw.copy()
    for column in CATEGORICAL:
        frame[column] = frame[column].astype(str).str.strip().replace('', np.nan)
    frame['BMI Category'] = frame['BMI Category'].replace({'Normal Weight': 'Normal'})
    blood = frame['Blood Pressure'].astype(str).str.strip()
    bad = blood.ne('') & ~blood.str.fullmatch(r'\d{2,3}/\d{2,3}')
    if bad.any():
        raise ValueError('Blood Pressure must have the form 120/80 or be empty.')
    split = blood.str.extract(r'^(\d{2,3})/(\d{2,3})$')
    frame['Systolic'], frame['Diastolic'] = split[0], split[1]
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column].replace('', np.nan), errors='raise')
        if np.isinf(frame[column]).any():
            raise ValueError(f'{column} contains an infinite value.')
    y = frame[TARGET].astype(str).str.strip().replace({'None': 'No disorder'})
    if not set(y).issubset(LABELS) or set(y) != set(LABELS):
        raise ValueError('Target must contain the three expected nonempty classes.')
    X = frame[FEATURES].copy()
    # Equal predictors stay together even if their target labels conflict.
    groups = pd.util.hash_pandas_object(X, index=False).astype(str)
    audit = {
        'rows': len(raw), 'raw_columns': len(raw.columns), 'features': len(FEATURES),
        'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'class_counts': {label: int((y == label).sum()) for label in LABELS},
        'unique_profiles': int(groups.nunique()),
        'duplicate_profile_rows': int(groups.duplicated().sum()),
        'conflicting_profiles': int(pd.DataFrame({'g': groups, 'y': y}).groupby('g')['y'].nunique().gt(1).sum()),
        'missing_predictors': {c: int(X[c].isna().sum()) for c in FEATURES},
        'categories': {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL},
        'numeric_ranges': {c: {'min': float(X[c].min()), 'max': float(X[c].max())} for c in NUMERIC},
        'class_by_gender': pd.crosstab(X['Gender'], y).reindex(columns=LABELS, fill_value=0).to_dict('index'),
    }
    return X, y, groups, raw, audit

def validate_prediction(values, reference):
    if not isinstance(values, dict):
        raise ValueError('Enter one set of predictor fields.')
    row = {}
    for column in NUMERIC:
        try:
            value = float(values[column])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f'Enter a number for {column}.') from None
        bounds = reference['numeric_ranges'][column]
        if not np.isfinite(value) or not bounds['min'] <= value <= bounds['max']:
            raise ValueError(f"{column} must be within the dataset range {bounds['min']:g}–{bounds['max']:g}.")
        row[column] = value
    for column in CATEGORICAL:
        value = values.get(column)
        if value not in reference['categories'][column]:
            raise ValueError(f'Choose a listed value for {column}.')
        row[column] = value
    if row['Systolic'] <= row['Diastolic']:
        raise ValueError('Systolic pressure must be greater than diastolic pressure.')
    return pd.DataFrame([row], columns=FEATURES)
