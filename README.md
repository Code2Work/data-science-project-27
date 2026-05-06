# Data Science Project 27 — Iris Classification Pipeline

**Modül**: ML-01 (Makine Öğrenmesine Giriş) • **Süre**: 2-3 saat

## 🎯 Proje Senaryosu

Bir tarım teknoloji şirketinde (AgroTech) **junior data scientist** olarak işe başladın. Şirketin ilk görevi: çiçek örneklerinin **türünü otomatik sınıflandıran bir model** eğitmek. Botanikçilerin yorucu manuel işini otomatikleştireceksin.

Bu projede klasik Iris veri setini kullanacaksın ama production mantığıyla:
- Model eğitme + değerlendirme + kaydetme
- Yeni veri için tahmin API'si
- Hiperparametre tuning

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

## 📊 Başarı Kriterleri

- ✅ Tüm testler pass
- ✅ `run_pipeline()` çıktısında `test_accuracy > 0.9`
- ✅ Model dosyası yükleme/kaydetme çalışıyor

## 💡 İpuçları

- Iris 3 sınıflı dengeli veri → stratify'ı unutma
- KNN mesafe tabanlı → scaling **şart**
- k çift sayı seçme (3, 5, 7... tek sayı seç — tie kırmak için)
- `random_state=42` her yerde — tekrarlanabilirlik

## 🚫 Dikkat

- `test_question.py` dosyasını **değiştirme**
- Data klasörü dışındaki kodlara dokunma
- `random_state` değerlerini değiştirme (testler fail olur)
