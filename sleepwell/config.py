from pathlib import Path
import os

# Keep this small course experiment lightweight; avoids physical-core discovery on Windows.
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '2')

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'data' / 'Sleep_health_and_lifestyle_dataset.csv'
ARTIFACTS = ROOT / 'artifacts'
REPORTS = ROOT / 'reports'
TARGET = 'Sleep Disorder'
LABELS = ['No disorder', 'Insomnia', 'Sleep Apnea']
CATEGORICAL = ['Gender', 'Occupation', 'BMI Category']
NUMERIC = ['Age', 'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level',
           'Stress Level', 'Heart Rate', 'Daily Steps', 'Systolic', 'Diastolic']
FEATURES = NUMERIC + CATEGORICAL
SEED = 42
