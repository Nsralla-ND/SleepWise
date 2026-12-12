"""Course protocol. Keep split_data in split.py for the separate grouped audit."""
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import SEED


def course_split(X, y):
    train, test = train_test_split(
        range(len(y)), test_size=0.30, stratify=y, random_state=SEED
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = list(folds.split(X.iloc[train], y.iloc[train]))
    return train, test, cv
