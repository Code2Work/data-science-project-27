import pytest
import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tasks.task_manager import (
    load_iris_data, split_data, scale_features, train_knn_model,
    evaluate_model, predict_species, find_best_k, save_model, load_model, run_pipeline
)


# 1. load_iris_data
def test_load_iris_data_returns_dict():
    data = load_iris_data()
    assert isinstance(data, dict)
    assert set(data.keys()) == {'X', 'y', 'feature_names', 'target_names'}


def test_load_iris_data_shapes():
    data = load_iris_data()
    assert data['X'].shape == (150, 4)
    assert data['y'].shape == (150,)
    assert len(data['feature_names']) == 4
    assert len(data['target_names']) == 3


def test_load_iris_data_target_names():
    data = load_iris_data()
    assert 'setosa' in data['target_names']
    assert 'versicolor' in data['target_names']
    assert 'virginica' in data['target_names']


# 2. split_data
def test_split_data_sizes():
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    assert X_train.shape[0] == 120
    assert X_test.shape[0] == 30


def test_split_data_stratified():
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    # Her sınıftan test'te 10 tane olmalı (stratify=y)
    unique, counts = np.unique(y_test, return_counts=True)
    assert len(unique) == 3
    assert all(c == 10 for c in counts)


def test_split_data_reproducible():
    data = load_iris_data()
    X_train1, _, _, _ = split_data(data['X'], data['y'])
    X_train2, _, _, _ = split_data(data['X'], data['y'])
    assert np.array_equal(X_train1, X_train2)  # random_state=42 sabit


# 3. scale_features
def test_scale_features_mean_std():
    data = load_iris_data()
    X_train, X_test, _, _ = split_data(data['X'], data['y'])
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # Train scaled: mean≈0, std≈1
    np.testing.assert_allclose(X_train_sc.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(X_train_sc.std(axis=0), 1, atol=1e-6)


def test_scale_features_shapes():
    data = load_iris_data()
    X_train, X_test, _, _ = split_data(data['X'], data['y'])
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)
    assert X_train_sc.shape == X_train.shape
    assert X_test_sc.shape == X_test.shape


# 4. train_knn_model
def test_train_knn_model_type():
    from sklearn.neighbors import KNeighborsClassifier
    data = load_iris_data()
    X_train, _, y_train, _ = split_data(data['X'], data['y'])
    X_train_sc, _, _ = scale_features(X_train, data['X'][:30])
    model = train_knn_model(X_train_sc, y_train, k=5)
    assert isinstance(model, KNeighborsClassifier)
    assert model.n_neighbors == 5


# 5. evaluate_model
def test_evaluate_model_returns_dict():
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    X_train_sc, X_test_sc, _ = scale_features(X_train, X_test)
    model = train_knn_model(X_train_sc, y_train, k=5)
    result = evaluate_model(model, X_test_sc, y_test)
    assert 'accuracy' in result
    assert 'confusion_matrix' in result
    assert 0 <= result['accuracy'] <= 1
    assert result['confusion_matrix'].shape == (3, 3)


def test_evaluate_model_high_accuracy():
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    X_train_sc, X_test_sc, _ = scale_features(X_train, X_test)
    model = train_knn_model(X_train_sc, y_train, k=5)
    result = evaluate_model(model, X_test_sc, y_test)
    assert result['accuracy'] > 0.85  # iris + knn normalde %95+


# 6. predict_species
def test_predict_species_setosa():
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)
    model = train_knn_model(X_train_sc, y_train, k=5)

    # Klasik setosa
    pred = predict_species(model, scaler, [5.1, 3.5, 1.4, 0.2], data['target_names'])
    assert pred == 'setosa'


def test_predict_species_virginica():
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)
    model = train_knn_model(X_train_sc, y_train, k=5)

    # Klasik virginica
    pred = predict_species(model, scaler, [6.9, 3.1, 5.4, 2.1], data['target_names'])
    assert pred == 'virginica'


# 7. find_best_k
def test_find_best_k_returns_structure():
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    X_train_sc, X_test_sc, _ = scale_features(X_train, X_test)
    result = find_best_k(X_train_sc, y_train, X_test_sc, y_test, [1, 3, 5, 7, 11])
    assert set(result.keys()) == {'best_k', 'best_accuracy', 'all_scores'}
    assert result['best_k'] in [1, 3, 5, 7, 11]
    assert 0 <= result['best_accuracy'] <= 1
    assert len(result['all_scores']) == 5


# 8-9. save_model + load_model
def test_save_load_model(tmp_path):
    data = load_iris_data()
    X_train, X_test, y_train, _ = split_data(data['X'], data['y'])
    X_train_sc, _, scaler = scale_features(X_train, X_test)
    model = train_knn_model(X_train_sc, y_train, k=5)

    path = str(tmp_path / 'test_model.pkl')
    save_model(model, scaler, path)
    assert os.path.exists(path)

    loaded = load_model(path)
    assert 'model' in loaded
    assert 'scaler' in loaded


# 10. run_pipeline
def test_run_pipeline_full():
    result = run_pipeline()
    assert 'test_accuracy' in result
    assert 'best_k' in result
    assert 'best_k_accuracy' in result
    assert 'sample_prediction' in result
    assert result['test_accuracy'] > 0.85
    assert result['best_k_accuracy'] > 0.85


# ──────────────────────────────────────────────────────
# Kaizu skor gönderimi — bu kısma DOKUNMA
# ──────────────────────────────────────────────────────

import requests


def _send_score(user_score):
    """Kaizu API'sine skor gönder. user_id ve project_id kaizu_config'ten gelir."""
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    try:
        from kaizu_config import USER_ID, PROJECT_ID
    except ImportError:
        print("⚠️  kaizu_config.py bulunamadı — skor gönderilmeyecek.")
        return

    if USER_ID == 0:
        print("⚠️  kaizu_config.py'de USER_ID=0 — kendi ID'ni yazmadın, skor gönderilmeyecek.")
        return

    url = "https://kaizu-api-8cd10af40cb3.herokuapp.com/projectLog"
    payload = {
        "user_id": USER_ID,
        "project_id": PROJECT_ID,
        "user_score": user_score,
        "is_auto": True,
    }
    try:
        r = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=10)
        if r.status_code in (200, 201):
            print(f"✅ Skor gönderildi: {user_score}")
        else:
            print(f"⚠️  Skor gönderilemedi (HTTP {r.status_code})")
    except Exception as e:
        print(f"⚠️  Skor gönderilirken hata: {e}")


class _ResultCollector:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1


def run_tests():
    """Tüm testleri çalıştır + skoru Kaizu'ya gönder."""
    collector = _ResultCollector()
    pytest.main([os.path.dirname(__file__), "-q"], plugins=[collector])
    total = collector.passed + collector.failed
    if total == 0:
        print("Hiç test çalışmadı.")
        return
    user_score = round((collector.passed / total) * 100, 2)
    print(f"\n📊 Toplam başarılı : {collector.passed}/{total}")
    print(f"📊 Skor            : {user_score}")
    _send_score(user_score)


if __name__ == "__main__":
    run_tests()
