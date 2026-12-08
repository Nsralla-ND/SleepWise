"""Download the chosen dataset from its publisher; never extract arbitrary paths."""
from pathlib import Path
import csv
import hashlib
import io
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAGE = 'https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset'
URL = 'https://www.kaggle.com/api/v1/datasets/download/uom190346a/sleep-health-and-lifestyle-dataset'
TARGET = ROOT / 'data' / 'Sleep_health_and_lifestyle_dataset.csv'

def download():
    request = urllib.request.Request(URL, headers={'User-Agent': 'Sleepwell-course-project/1.0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = response.read(5_000_000)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        candidates = [n for n in bundle.namelist() if Path(n).name.lower() == TARGET.name.lower()]
        if len(candidates) != 1:
            raise ValueError('Expected exactly one Sleep Health dataset CSV in the publisher archive.')
        raw = bundle.read(candidates[0])
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    if not rows or 'Sleep Disorder' not in rows[0] or 'Person ID' not in rows[0]:
        raise ValueError('Publisher file does not match the selected classification dataset.')
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(raw)
    provenance = {'publisher_page': PAGE, 'download_url': URL,
                  'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(rows),
                  'columns': list(rows[0]), 'target_counts': {label: sum(r['Sleep Disorder'] == label for r in rows) for label in sorted({r['Sleep Disorder'] for r in rows})}}
    (TARGET.parent / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance, indent=2))

if __name__ == '__main__':
    download()
