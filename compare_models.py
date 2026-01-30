"""
Script untuk membandingkan berbagai algoritma Machine Learning
untuk klasifikasi benang dan menemukan model dengan akurasi terbaik.

Algoritma yang dibandingkan:
1. KNN (K-Nearest Neighbors) - baseline
2. KNN dengan GridSearch (tuning hyperparameter)
3. Random Forest
4. Random Forest dengan Boosting (tuning)
5. Gradient Boosting
6. XGBoost
7. AdaBoost
8. Support Vector Machine (SVM)
9. Logistic Regression
10. Extra Trees
"""

import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier, 
    AdaBoostClassifier,
    ExtraTreesClassifier,
    BaggingClassifier
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Coba import XGBoost jika tersedia
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️ XGBoost tidak terinstal. Install dengan: pip install xgboost")

# --- KONFIGURASI ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "yarn_dataset.csv")
DATA_FILE_EXTENDED = os.path.join(BASE_DIR, "data", "yarn_dataset_extended.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

def load_data(use_extended=False):
    """Load dataset dan persiapkan X, y"""
    if use_extended and os.path.exists(DATA_FILE_EXTENDED):
        print(f"📂 Memuat dataset extended dari: {DATA_FILE_EXTENDED}")
        df = pd.read_csv(DATA_FILE_EXTENDED)
        feature_cols = ['L', 'a', 'b', 'std_L', 'std_a', 'std_b']
    else:
        print(f"📂 Memuat dataset dari: {DATA_FILE}")
        df = pd.read_csv(DATA_FILE)
        feature_cols = ['L', 'a', 'b']
    
    print(f"✅ Dataset dimuat: {len(df)} baris data")
    print(f"   Fitur yang digunakan: {feature_cols}")
    print(f"   Jumlah kelas: {df['Label'].nunique()}")
    print(f"   Distribusi kelas:\n{df['Label'].value_counts()}\n")
    
    X = df[feature_cols]
    y = df['Label']
    
    return X, y, feature_cols

def evaluate_models(X_train, X_test, y_train, y_test, use_scaling=False):
    """Evaluasi berbagai model dan kembalikan hasil perbandingan"""
    
    results = []
    
    # Scaling jika diperlukan
    scaler = StandardScaler()
    if use_scaling:
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test
    
    # Label Encoding untuk XGBoost
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    
    models = {}
    
    # ===========================================
    # 1. KNN Original (k=8)
    # ===========================================
    print("🔄 1. Training KNN Original (k=8)...")
    knn_orig = KNeighborsClassifier(n_neighbors=8, weights='distance')
    knn_orig.fit(X_train_scaled, y_train)
    models['KNN Original (k=8)'] = knn_orig
    
    train_acc = accuracy_score(y_train, knn_orig.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, knn_orig.predict(X_test_scaled))
    results.append({
        'Model': 'KNN Original (k=8)',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 2. KNN dengan GridSearch
    # ===========================================
    print("🔄 2. Training KNN dengan GridSearch...")
    knn_params = {
        'n_neighbors': [3, 5, 7, 9, 11, 15],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan', 'minkowski']
    }
    knn_grid = GridSearchCV(KNeighborsClassifier(), knn_params, cv=5, scoring='accuracy', n_jobs=-1)
    knn_grid.fit(X_train_scaled, y_train)
    best_knn = knn_grid.best_estimator_
    models['KNN Tuned'] = best_knn
    
    train_acc = accuracy_score(y_train, best_knn.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, best_knn.predict(X_test_scaled))
    results.append({
        'Model': f'KNN Tuned {knn_grid.best_params_}',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Best params: {knn_grid.best_params_}")
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 3. Random Forest
    # ===========================================
    print("🔄 3. Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf
    
    train_acc = accuracy_score(y_train, rf.predict(X_train))
    test_acc = accuracy_score(y_test, rf.predict(X_test))
    results.append({
        'Model': 'Random Forest (100 trees)',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 4. Random Forest Tuned
    # ===========================================
    print("🔄 4. Training Random Forest Tuned...")
    rf_params = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, scoring='accuracy', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_
    models['Random Forest Tuned'] = best_rf
    
    train_acc = accuracy_score(y_train, best_rf.predict(X_train))
    test_acc = accuracy_score(y_test, best_rf.predict(X_test))
    results.append({
        'Model': 'Random Forest Tuned',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Best params: {rf_grid.best_params_}")
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 5. Gradient Boosting
    # ===========================================
    print("🔄 5. Training Gradient Boosting...")
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    models['Gradient Boosting'] = gb
    
    train_acc = accuracy_score(y_train, gb.predict(X_train))
    test_acc = accuracy_score(y_test, gb.predict(X_test))
    results.append({
        'Model': 'Gradient Boosting',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 6. XGBoost (jika tersedia)
    # ===========================================
    if XGBOOST_AVAILABLE:
        print("🔄 6. Training XGBoost...")
        xgb = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
        xgb.fit(X_train, y_train_encoded)
        models['XGBoost'] = xgb
        
        train_acc = accuracy_score(y_train_encoded, xgb.predict(X_train))
        test_acc = accuracy_score(y_test_encoded, xgb.predict(X_test))
        results.append({
            'Model': 'XGBoost',
            'Train Accuracy': train_acc,
            'Test Accuracy': test_acc,
            'Difference': train_acc - test_acc
        })
        print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
        
        # XGBoost Tuned
        print("🔄 6b. Training XGBoost Tuned...")
        xgb_params = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0]
        }
        xgb_grid = GridSearchCV(
            XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss'),
            xgb_params, cv=5, scoring='accuracy', n_jobs=-1
        )
        xgb_grid.fit(X_train, y_train_encoded)
        best_xgb = xgb_grid.best_estimator_
        models['XGBoost Tuned'] = best_xgb
        
        train_acc = accuracy_score(y_train_encoded, best_xgb.predict(X_train))
        test_acc = accuracy_score(y_test_encoded, best_xgb.predict(X_test))
        results.append({
            'Model': 'XGBoost Tuned',
            'Train Accuracy': train_acc,
            'Test Accuracy': test_acc,
            'Difference': train_acc - test_acc
        })
        print(f"   Best params: {xgb_grid.best_params_}")
        print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 7. AdaBoost
    # ===========================================
    print("🔄 7. Training AdaBoost...")
    ada = AdaBoostClassifier(n_estimators=100, random_state=42)
    ada.fit(X_train, y_train)
    models['AdaBoost'] = ada
    
    train_acc = accuracy_score(y_train, ada.predict(X_train))
    test_acc = accuracy_score(y_test, ada.predict(X_test))
    results.append({
        'Model': 'AdaBoost',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 8. SVM
    # ===========================================
    print("🔄 8. Training SVM...")
    svm = SVC(kernel='rbf', random_state=42)
    svm.fit(X_train_scaled, y_train)
    models['SVM (RBF)'] = svm
    
    train_acc = accuracy_score(y_train, svm.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, svm.predict(X_test_scaled))
    results.append({
        'Model': 'SVM (RBF Kernel)',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 9. Extra Trees
    # ===========================================
    print("🔄 9. Training Extra Trees...")
    et = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    et.fit(X_train, y_train)
    models['Extra Trees'] = et
    
    train_acc = accuracy_score(y_train, et.predict(X_train))
    test_acc = accuracy_score(y_test, et.predict(X_test))
    results.append({
        'Model': 'Extra Trees',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    # ===========================================
    # 10. Bagging Classifier (KNN)
    # ===========================================
    print("🔄 10. Training Bagging KNN...")
    bag_knn = BaggingClassifier(
        estimator=KNeighborsClassifier(n_neighbors=5, weights='distance'),
        n_estimators=50, random_state=42, n_jobs=-1
    )
    bag_knn.fit(X_train_scaled, y_train)
    models['Bagging KNN'] = bag_knn
    
    train_acc = accuracy_score(y_train, bag_knn.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, bag_knn.predict(X_test_scaled))
    results.append({
        'Model': 'Bagging KNN',
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Difference': train_acc - test_acc
    })
    print(f"   Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}%")
    
    return results, models, scaler, le

def print_comparison_table(results):
    """Cetak tabel perbandingan hasil"""
    df = pd.DataFrame(results)
    df = df.sort_values('Test Accuracy', ascending=False)
    
    print("\n" + "="*80)
    print("📊 HASIL PERBANDINGAN SEMUA MODEL")
    print("="*80)
    
    print(f"\n{'Model':<40} {'Train Acc':<12} {'Test Acc':<12} {'Difference':<12}")
    print("-"*76)
    
    for idx, row in df.iterrows():
        model_name = row['Model'][:38]
        train = f"{row['Train Accuracy']*100:.2f}%"
        test = f"{row['Test Accuracy']*100:.2f}%"
        diff = f"{row['Difference']*100:.2f}%"
        print(f"{model_name:<40} {train:<12} {test:<12} {diff:<12}")
    
    print("-"*76)
    
    # Model terbaik
    best_model = df.iloc[0]
    print(f"\n🏆 MODEL TERBAIK: {best_model['Model']}")
    print(f"   Train Accuracy: {best_model['Train Accuracy']*100:.2f}%")
    print(f"   Test Accuracy: {best_model['Test Accuracy']*100:.2f}%")
    
    return df

def save_best_model(models, results, scaler, le, model_dir):
    """Simpan model terbaik"""
    df = pd.DataFrame(results)
    df = df.sort_values('Test Accuracy', ascending=False)
    best_model_name = df.iloc[0]['Model']
    
    # Cari model yang sesuai
    for name, model in models.items():
        if name in best_model_name or best_model_name.startswith(name):
            best_model = model
            break
    else:
        # Fallback ke nama pertama
        best_model = list(models.values())[0]
        best_model_name = list(models.keys())[0]
    
    # Simpan model
    model_path = os.path.join(model_dir, "best_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"\n💾 Model terbaik disimpan ke: {model_path}")
    
    # Simpan scaler dan label encoder
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    le_path = os.path.join(model_dir, "label_encoder.pkl")
    joblib.dump(scaler, scaler_path)
    joblib.dump(le, le_path)
    print(f"💾 Scaler disimpan ke: {scaler_path}")
    print(f"💾 Label Encoder disimpan ke: {le_path}")
    
    return best_model, best_model_name

def detailed_evaluation(model, X_test, y_test, model_name, scaler=None, le=None, needs_scaling=False, needs_encoding=False):
    """Evaluasi detail untuk model terbaik"""
    print(f"\n📋 EVALUASI DETAIL: {model_name}")
    print("="*60)
    
    X_eval = X_test
    y_eval = y_test
    
    if needs_scaling and scaler is not None:
        X_eval = scaler.transform(X_test)
    
    if needs_encoding and le is not None:
        y_eval = le.transform(y_test)
    
    y_pred = model.predict(X_eval)
    
    print("\nClassification Report:")
    if needs_encoding and le is not None:
        print(classification_report(y_eval, y_pred, target_names=[str(c) for c in le.classes_]))
    else:
        print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_eval, y_pred))

def main():
    print("="*80)
    print("🎯 PERBANDINGAN MODEL MACHINE LEARNING UNTUK KLASIFIKASI BENANG")
    print("="*80)
    
    # ==========================================
    # BAGIAN 1: Dataset Standard (L, a, b)
    # ==========================================
    print("\n" + "="*80)
    print("📁 BAGIAN 1: Dataset Standard (Fitur: L, a, b)")
    print("="*80)
    
    X, y, feature_cols = load_data(use_extended=False)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\nUkuran data train: {len(X_train)}")
    print(f"Ukuran data test: {len(X_test)}")
    
    results_std, models_std, scaler_std, le_std = evaluate_models(X_train, X_test, y_train, y_test, use_scaling=True)
    df_std = print_comparison_table(results_std)
    
    # ==========================================
    # BAGIAN 2: Dataset Extended (+ tekstur)
    # ==========================================
    if os.path.exists(DATA_FILE_EXTENDED):
        print("\n" + "="*80)
        print("📁 BAGIAN 2: Dataset Extended (Fitur: L, a, b, std_L, std_a, std_b)")
        print("="*80)
        
        X_ext, y_ext, feature_cols_ext = load_data(use_extended=True)
        X_train_ext, X_test_ext, y_train_ext, y_test_ext = train_test_split(X_ext, y_ext, test_size=0.2, random_state=42)
        
        print(f"\nUkuran data train: {len(X_train_ext)}")
        print(f"Ukuran data test: {len(X_test_ext)}")
        
        results_ext, models_ext, scaler_ext, le_ext = evaluate_models(X_train_ext, X_test_ext, y_train_ext, y_test_ext, use_scaling=True)
        df_ext = print_comparison_table(results_ext)
        
        # ==========================================
        # PERBANDINGAN AKHIR
        # ==========================================
        print("\n" + "="*80)
        print("📊 PERBANDINGAN AKHIR: Dataset Standard vs Extended")
        print("="*80)
        
        best_std = df_std.iloc[0]
        best_ext = df_ext.iloc[0]
        
        print(f"\n🏆 Terbaik Dataset Standard:")
        print(f"   Model: {best_std['Model']}")
        print(f"   Test Accuracy: {best_std['Test Accuracy']*100:.2f}%")
        
        print(f"\n🏆 Terbaik Dataset Extended:")
        print(f"   Model: {best_ext['Model']}")
        print(f"   Test Accuracy: {best_ext['Test Accuracy']*100:.2f}%")
        
        # Pilih model terbaik keseluruhan
        if best_ext['Test Accuracy'] >= best_std['Test Accuracy']:
            print(f"\n✅ REKOMENDASI: Gunakan dataset EXTENDED dengan model {best_ext['Model']}")
            best_model, best_name = save_best_model(models_ext, results_ext, scaler_ext, le_ext, MODEL_DIR)
            
            # Cek apakah model perlu scaling
            needs_scaling = 'KNN' in best_name or 'SVM' in best_name or 'Bagging' in best_name
            needs_encoding = 'XGBoost' in best_name
            detailed_evaluation(best_model, X_test_ext, y_test_ext, best_name, scaler_ext, le_ext, needs_scaling, needs_encoding)
        else:
            print(f"\n✅ REKOMENDASI: Gunakan dataset STANDARD dengan model {best_std['Model']}")
            best_model, best_name = save_best_model(models_std, results_std, scaler_std, le_std, MODEL_DIR)
            
            needs_scaling = 'KNN' in best_name or 'SVM' in best_name or 'Bagging' in best_name
            needs_encoding = 'XGBoost' in best_name
            detailed_evaluation(best_model, X_test, y_test, best_name, scaler_std, le_std, needs_scaling, needs_encoding)
    else:
        # Hanya dataset standard
        best_model, best_name = save_best_model(models_std, results_std, scaler_std, le_std, MODEL_DIR)
        
        needs_scaling = 'KNN' in best_name or 'SVM' in best_name or 'Bagging' in best_name
        needs_encoding = 'XGBoost' in best_name
        detailed_evaluation(best_model, X_test, y_test, best_name, scaler_std, le_std, needs_scaling, needs_encoding)
    
    print("\n" + "="*80)
    print("✅ SELESAI! Model terbaik telah disimpan di folder models/")
    print("="*80)

if __name__ == "__main__":
    main()
