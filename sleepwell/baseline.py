from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from .config import LABELS

def metrics(y, predictions):
    return {'accuracy': float(accuracy_score(y, predictions)),
            'balanced_accuracy': float(balanced_accuracy_score(y, predictions)),
            'macro_precision': float(precision_score(y, predictions, average='macro', zero_division=0)),
            'macro_recall': float(recall_score(y, predictions, average='macro', zero_division=0)),
            'macro_f1': float(f1_score(y, predictions, average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y, predictions, average='weighted', zero_division=0)),
            'confusion_matrix': confusion_matrix(y, predictions, labels=LABELS).tolist(),
            'classification_report': classification_report(y, predictions, labels=LABELS, output_dict=True, zero_division=0)}

def evaluate_baseline(X_train, y_train, X_test, y_test, cv):
    baseline = DummyClassifier(strategy='most_frequent')
    scores = cross_val_score(baseline, X_train, y_train, cv=cv, scoring='f1_macro')
    baseline.fit(X_train, y_train)
    return {'name': 'Majority baseline', 'cv_mean': float(scores.mean()),
            'cv_std': float(scores.std()), 'test': metrics(y_test, baseline.predict(X_test))}
