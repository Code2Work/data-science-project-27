"""
DS-27 — Iris Classification Pipeline — ÇÖZÜM
Bu dosya öğrenciye verilmez — DB'de project_solutions'a girer.
reveal_date sonrası öğrenciye açılır.
"""

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def load_iris_data():
    iris = load_iris()
    return {
        'X': iris.data,
        'y': iris.target,
        'feature_names': list(iris.feature_names),
        'target_names': list(iris.target_names),
    }


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    return X_train_sc, X_test_sc, scaler


def train_knn_model(X_train, y_train, k=5):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
    }


def predict_species(model, scaler, measurements, target_names):
    X_new = np.array([measurements])
    X_new_sc = scaler.transform(X_new)
    pred_idx = model.predict(X_new_sc)[0]
    return target_names[pred_idx]


def find_best_k(X_train, y_train, X_test, y_test, k_values):
    all_scores = {}
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        all_scores[k] = acc

    best_k = max(all_scores, key=all_scores.get)
    return {
        'best_k': best_k,
        'best_accuracy': all_scores[best_k],
        'all_scores': all_scores,
    }


def save_model(model, scaler, path='model.pkl'):
    joblib.dump({'model': model, 'scaler': scaler}, path)
    return path


def load_model(path='model.pkl'):
    return joblib.load(path)


def run_pipeline():
    # 1. Load
    data = load_iris_data()

    # 2. Split
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])

    # 3. Scale
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # 4. Train (k=5)
    model = train_knn_model(X_train_sc, y_train, k=5)

    # 5. Evaluate
    eval_result = evaluate_model(model, X_test_sc, y_test)

    # 6. Predict sample (klasik setosa)
    sample_pred = predict_species(
        model, scaler, [5.1, 3.5, 1.4, 0.2], data['target_names']
    )

    # 7. Find best k
    best_k_result = find_best_k(
        X_train_sc, y_train, X_test_sc, y_test,
        k_values=[1, 3, 5, 7, 9, 11, 15, 21]
    )

    return {
        'test_accuracy': eval_result['accuracy'],
        'best_k': best_k_result['best_k'],
        'best_k_accuracy': best_k_result['best_accuracy'],
        'sample_prediction': sample_pred,
    }
