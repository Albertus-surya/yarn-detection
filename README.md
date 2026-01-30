# 🧶 Yarn Detection AI

Sistem deteksi benang berbasis Machine Learning dengan akurasi tinggi.

## 📊 Hasil Perbandingan Model

### Dataset Standard (3 Fitur: L, a, b) - 5 Kelas

| Model | Train Acc | Test Acc |
|-------|-----------|----------|
| **XGBoost** | 96.35% | **75.76%** |
| XGBoost Tuned | 90.18% | 75.19% |
| Random Forest Tuned | 87.38% | 74.62% |
| Gradient Boosting | 83.11% | 74.43% |
| KNN Original (k=8) | 99.19% | 71.40% |

### Dataset Extended (6 Fitur: L, a, b, std_L, std_a, std_b) - 30 Kelas

| Model | Train Acc | Test Acc |
|-------|-----------|----------|
| **Extra Trees** | 100.00% | **89.61%** |
| XGBoost Tuned | 99.95% | 88.24% |
| Random Forest Tuned | 100.00% | 88.02% |
| Random Forest | 100.00% | 87.80% |
| XGBoost | 100.00% | 87.30% |
| KNN Original (k=8) | 100.00% | 82.60% |

## 🏆 Model Terbaik

**Extra Trees Classifier** dengan dataset extended (6 fitur) menghasilkan akurasi test **89.61%**, meningkat **18.21%** dari KNN Original.

## 📁 Struktur File

```
yarn-detection/
├── app_best.py          # Aplikasi dengan model terbaik (Extra Trees)
├── app_rf.py            # Aplikasi dengan Random Forest
├── compare_models.py    # Script perbandingan semua algoritma ML
├── train_model_rf.py    # Training Random Forest
├── data/
│   ├── yarn_dataset.csv          # Dataset standard (3 fitur)
│   └── yarn_dataset_extended.csv # Dataset extended (6 fitur)
├── models/
│   ├── best_model.pkl     # Model Extra Trees terbaik
│   ├── scaler.pkl         # StandardScaler
│   └── label_encoder.pkl  # Label Encoder
└── knn/
    ├── app.py             # Aplikasi KNN original
    └── train_model.py     # Training KNN
```

## 🚀 Cara Penggunaan

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Jalankan Perbandingan Model (Opsional)
```bash
python compare_models.py
```

### 3. Jalankan Aplikasi dengan Model Terbaik
```bash
streamlit run app_best.py
```

## 🔧 Algoritma yang Dibandingkan

Script `compare_models.py` membandingkan 11 algoritma:

1. KNN Original (k=8)
2. KNN Tuned (GridSearch)
3. Random Forest
4. Random Forest Tuned
5. Gradient Boosting
6. XGBoost
7. XGBoost Tuned
8. AdaBoost
9. SVM (RBF Kernel)
10. Extra Trees
11. Bagging KNN

## 📈 Fitur yang Digunakan

Dataset Extended menggunakan 6 fitur dari ruang warna LAB:

- **L** (Lightness) - Kecerahan
- **a** (Green-Red) - Komponen warna hijau-merah
- **b** (Blue-Yellow) - Komponen warna biru-kuning
- **std_L** - Standar deviasi L (tekstur)
- **std_a** - Standar deviasi a (tekstur)
- **std_b** - Standar deviasi b (tekstur)

Fitur standar deviasi menambah informasi tekstur yang membantu membedakan benang dengan warna mirip tapi tekstur berbeda.
