import json
from .config import REPORTS
from .data import load_data

def main():
    X, y, groups, raw, audit = load_data()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / 'data_profile.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    X.describe(include='all').to_csv(REPORTS / 'descriptive_statistics.csv')
    print(json.dumps({k: audit[k] for k in ['rows', 'class_counts', 'unique_profiles', 'duplicate_profile_rows', 'conflicting_profiles']}, indent=2))

if __name__ == '__main__':
    main()
