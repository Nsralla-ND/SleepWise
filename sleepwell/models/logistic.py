from sklearn.linear_model import LogisticRegression

def specification(seed=42):
    return 'Logistic regression', LogisticRegression(max_iter=3000, random_state=seed), {
        'model__C': [0.1, 1.0, 10.0], 'model__class_weight': [None, 'balanced']}
