from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ..config import SEED


def candidates():
    return {
        "Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-5, 0.01]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [3, 6, None], "min_samples_leaf": [1, 4]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1),
                          {"n_estimators": [50, 100], "max_depth": [5, None]}),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, n_estimators=50),
                    {"max_depth": [2, 4], "learning_rate": [0.05, 0.2]}),
        "SVM": (SVC(probability=True, random_state=SEED),
                {"C": [0.5, 2, 10], "gamma": ["scale", 0.1]}),
    }
