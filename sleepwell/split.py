import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from .config import SEED, LABELS

def split_data(X, y, groups, outer_folds=5, inner_folds=5, seed=SEED):
    if outer_folds not in (3, 4, 5) or inner_folds not in (3, 5):
        raise ValueError('Choose a supported holdout fraction and CV fold count.')
    outer = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    # First predetermined fold: do not search seeds for favourable test scores.
    train, test = next(outer.split(X, y, groups))
    splitter = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    cv = list(splitter.split(X.iloc[train], y.iloc[train], groups.iloc[train]))
    def verify(a, b):
        if set(groups.iloc[a]) & set(groups.iloc[b]):
            raise ValueError('Predictor-profile leakage detected between partitions.')
        if set(y.iloc[a]) != set(LABELS) or set(y.iloc[b]) != set(LABELS):
            raise ValueError('A partition is missing a class; use a different fold configuration.')
    verify(train, test)
    for fit, validate in cv:
        verify(train[fit], train[validate])
    return train, test, cv
