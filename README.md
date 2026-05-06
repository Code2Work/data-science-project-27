# Data Science Project 27 — Iris Classification Pipeline

**Modül**: ML-01 (Makine Öğrenmesine Giriş) • **Süre**: 2-3 saat

## 🎯 Proje Senaryosu

Bir tarım teknoloji şirketinde (AgroTech) **junior data scientist** olarak işe başladın. Şirketin ilk görevi: çiçek örneklerinin **türünü otomatik sınıflandıran bir model** eğitmek. Botanikçilerin yorucu manuel işini otomatikleştireceksin.

Bu projede klasik Iris veri setini kullanacaksın ama production mantığıyla:
- Model eğitme + değerlendirme + kaydetme
- Yeni veri için tahmin API'si
- Hiperparametre tuning

Bu projede ML-01 dersinde öğrendiklerini birleştirip uygulayacaksın:
- ✅ **train_test_split** + stratify (sınıf dengesi)
- ✅ **StandardScaler** + fit_transform/transform farkı
- ✅ **KNeighborsClassifier** (fit, predict, score API)
- ✅ **Confusion matrix** (sınıf bazında hata analizi)
- ✅ **K optimizasyonu** (en iyi `k` değerini bulma)
- ✅ **Model persistence** (joblib ile kaydet/yükle)

## 📦 Proje Kurulumu

```bash
# Fork + clone
git clone <your-fork-url>
cd data-science-project-27

# Virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate          # Windows

# Dependencies
pip install -r requirements.txt

# Auto test runner (dosya değişince çalışır)
python watch.py

# Manuel test
pytest tests/test_question.py -v
```

## 🔑 Kaizu Bağlantısı — `kaizu_config.py`

Skorunun Kaizu hesabına yazılması için **`kaizu_config.py`** dosyasını aç ve **`USER_ID`** alanını kendi user_id'nle değiştir:

```python
USER_ID = 0      # ← Kaizu profilinden alıp buraya yaz
PROJECT_ID = 707 # ← Bu projeye ait, dokunma
```

User_id'ni Kaizu profilinden bulabilirsin (Profile → Settings → User ID).

Skor göndermek için tüm testleri toplu çalıştırmalısın:

```bash
python tests/test_question.py
```

Bu komut tüm testleri çalıştırır, **passed/total oranını otomatik Kaizu'ya gönderir**. Geliştirme sırasında `pytest -v` kullanmaya devam edebilirsin (skor göndermez).

## 📋 Görevler (`tasks/task_manager.py`)

`task_manager.py` dosyasındaki fonksiyonları sırayla doldur. Her task altta testler pass olana kadar düzenlenmeli.

1. **`load_iris_data()`** — sklearn'den Iris yükle, `X`, `y`, `feature_names`, `target_names` dön
2. **`split_data(X, y)`** — %80 train + %20 test, `random_state=42`, `stratify=y`
3. **`scale_features(X_train, X_test)`** — StandardScaler, fit_transform(train) + transform(test)
4. **`train_knn_model(X_train, y_train, k)`** — KNN classifier eğit, modeli dön
5. **`evaluate_model(model, X_test, y_test)`** — accuracy + confusion matrix dict olarak dön
6. **`predict_species(model, scaler, measurements)`** — yeni çiçek için tür tahmini
7. **`find_best_k(X_train, y_train, X_test, y_test, k_values)`** — en iyi k'yı bul
8. **`save_model(model, scaler, path)`** — pickle ile kaydet
9. **`load_model(path)`** — pickle'dan yükle
10. **`run_pipeline()`** — yukarıdakileri birleştirip sonuç dict döndür

## 🎓 Öğrenme Hedefleri

Bu projeyi bitirdiğinde:
- [x] sklearn Estimator API'sini (`fit/predict/score`) kullanabileceksin
- [x] train/test/stratify parametrelerini doğru set edebileceksin
- [x] fit_transform vs transform farkını pratikte göreceksin
- [x] Hiperparametre tuning temelini öğreneceksin
- [x] Model persistence (pickle) ile production'a hazırlık yapacaksın

## 🧪 Testler

Test dosyası: `tests/test_question.py` (16 test)

Tümü pass olmalı:
- Veri yükleme + shape doğrulama
- Stratify çalışıyor mu (test setinde her sınıftan 10 tane)
- StandardScaler ortalama=0, std=1
- KNN modeli doğru tip
- Accuracy > 0.9 (Iris kolay veri)
- predict_species doğru tür isimleri döndürüyor
- find_best_k düzgün çalışıyor
- save/load model çalışıyor

## 📊 Beklenen Sonuçlar

```
Train: 120 örnek, Test: 30 örnek (stratify ile her sınıftan 10)
StandardScaler sonrası train ortalama ≈ 0, std ≈ 1
KNN (k=5) test accuracy: ~%96-100
Confusion matrix: çoğunlukla köşegen, az hata
En iyi k: genellikle 5-10 arası
```

## 💡 İpuçları

- Iris 3 sınıflı dengeli veri → stratify'ı unutma
- KNN mesafe tabanlı → scaling **şart**
- k çift sayı seçme (3, 5, 7... tek sayı seç — tie kırmak için)
- `random_state=42` her yerde — tekrarlanabilirlik

## 🚫 Dikkat

- `tests/test_question.py` dosyasını **değiştirme**
- `random_state=42` değerini değiştirme (testler fail olur)
- `_solution/` klasörü yok (DB'de saklanır, dersin haftası geçince açılır)
- Dokunabileceğin **2 dosya**: `tasks/task_manager.py` (kodu yaz) + `kaizu_config.py` (sadece USER_ID)
