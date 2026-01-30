"""
Train Model Extra Trees untuk Yarn Detection
Algoritma: Extra Trees Classifier
Akurasi Test: ~89%

Menggunakan dataset extended (6 fitur: L, a, b, std_L, std_a, std_b)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "yarn_dataset_extended.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models_et")
MODEL_FILE = os.path.join(MODEL_DIR, "et_yarn_model.pkl")

# Buat folder models_et jika belum ada
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

def train():
    print("="*60)
    print("🌲 TRAINING EXTRA TREES CLASSIFIER")
    print("="*60)
    
    # Cek dataset
    if not os.path.exists(DATA_FILE):
        print(f"❌ Dataset tidak ditemukan: {DATA_FILE}")
        print("💡 Jalankan data_collector_v2.py terlebih dahulu!")
        return

    # Load dataset
    print(f"\n📂 Memuat dataset dari: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)
    
    if df.empty:
        print("❌ Dataset kosong!")
        return
    
    print(f"✅ Dataset dimuat: {len(df)} baris data")
    print(f"   Jumlah kelas: {df['Label'].nunique()}")
    print(f"\n📊 Distribusi kelas:")
    print(df['Label'].value_counts())

    # Persiapan fitur (6 kolom)
    X = df[['L', 'a', 'b', 'std_L', 'std_a', 'std_b']]
    y = df['Label']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\n📈 Ukuran data:")
    print(f"   Train: {len(X_train)} sampel")
    print(f"   Test: {len(X_test)} sampel")

    # Training Extra Trees
    print("\n🔄 Training Extra Trees Classifier...")
    et = ExtraTreesClassifier(
        n_estimators=100,      # Jumlah pohon
        max_depth=None,        # Kedalaman tidak dibatasi
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1              # Gunakan semua CPU
    )
    et.fit(X_train, y_train)

    # Evaluasi
    y_pred_train = et.predict(X_train)
    y_pred_test = et.predict(X_test)
    
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)
    
    print("\n" + "="*60)
    print("📊 HASIL EVALUASI")
    print("="*60)
    print(f"🎯 Akurasi Train: {acc_train*100:.2f}%")
    print(f"🎯 Akurasi Test:  {acc_test*100:.2f}%")
    print("="*60)
    
    print("\n📋 Classification Report (Test):")
    print(classification_report(y_test, y_pred_test))

    # Simpan model
    print(f"\n💾 Menyimpan model ke: {MODEL_FILE}")
    joblib.dump(et, MODEL_FILE)
    
    print("\n✅ Training selesai!")
    print(f"   Model disimpan di: {MODEL_FILE}")
    print(f"   Jalankan: streamlit run app_et.py")

if __name__ == "__main__":
    train()
