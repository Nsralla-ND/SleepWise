"""Temporary, per-browser datasets for the single-process classroom app."""
import csv
from collections import OrderedDict
from io import StringIO
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

from flask import session

from .config import DATA_PATH, CATEGORICAL, NUMERIC
from .data import load_data
from .protocol import course_split

_cache = OrderedDict()
_lock = Lock()


def read_upload(file):
    if not file or not file.filename.lower().endswith(".csv"):
        raise ValueError("Choose a .csv file first.")
    content = file.read(1_000_001)
    if len(content) > 1_000_000:
        raise ValueError("Choose a CSV smaller than 1 MB.")
    try:
        text = content.decode("utf-8-sig")
        rows = csv.reader(StringIO(text, newline=""), strict=True)
        header = next(rows, [])
        with DATA_PATH.open(encoding="utf-8-sig") as original:
            expected = next(csv.reader(original))
        if len(header) != len(expected) or set(header) != set(expected):
            raise ValueError("Use the 13 column names in the example CSV, including Sleep Disorder.")
        for number, row in enumerate(rows, 1):
            if number > 3000:
                raise ValueError("Use at most 3,000 records.")
            if len(row) != len(header) or any(len(v) > 100 or "\x00" in v for v in row):
                raise ValueError(f"Check record {number}. Use 13 fields of up to 100 characters each.")
            if not row[header.index("Person ID")].strip():
                raise ValueError(f"Person ID is empty in record {number}.")
    except (UnicodeError, csv.Error):
        raise ValueError("Use a comma-separated UTF-8 CSV file.") from None
    with TemporaryDirectory() as folder:
        path = Path(folder) / "data.csv"
        path.write_bytes(content)
        X, y, groups, _, audit = load_data(path)
    if min(audit["class_counts"].values()) < 8:
        raise ValueError("Include at least 8 records per class for the split and five folds.")
    if any(X[key].nunique() > 50 for key in CATEGORICAL):
        raise ValueError("Use at most 50 categories per categorical field.")
    if (X[NUMERIC].abs() > 1e7).any().any() or (X.Systolic <= X.Diastolic).any():
        raise ValueError("Check numeric values and ensure systolic pressure exceeds diastolic.")
    train, _, folds = course_split(X, y)
    for fit, _ in folds:
        if X.iloc[train].iloc[fit].isna().all().any():
            raise ValueError("A training fold has an entirely empty column. Supply more values.")
    return X, y, groups, None, audit


def active_upload(new_data=None, clear=False):
    # A signed cookie carries only the lookup key. Never use a filename as a path.
    with _lock:
        now = monotonic()
        while _cache and next(iter(_cache.values()))[0] < now - 3600:
            _cache.popitem(last=False)
        key = session.get("dataset_id")
        if clear or new_data is not None:
            _cache.pop(key, None)
            session.pop("dataset_id", None)
            if clear:
                return None
            key = session["dataset_id"] = token_urlsafe(24)
            _cache[key] = (now, new_data, {})
            if len(_cache) > 12:
                _cache.popitem(last=False)
        if key not in _cache:
            session.pop("dataset_id", None)
            return None
        _, data, models = _cache[key]
        _cache[key] = (now, data, models)
        _cache.move_to_end(key)
        return data, models
