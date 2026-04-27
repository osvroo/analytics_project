import pandas as pd
import numpy as np
import os
import time
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer

# =========================================================
# 1. PFADE DEFINIEREN
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# Wir laden direkt die sauberen OHE-Dateien
TRAIN_PATH = os.path.join(DATA_DIR, "train_encoded_ohe.csv")
VAL_PATH = os.path.join(DATA_DIR, "val_encoded_ohe.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_encoded_ohe.csv")

# Ausgabe-Pfade
OUT_TRAIN_PATH = os.path.join(DATA_DIR, "train_encoded_imputed.csv")
OUT_VAL_PATH = os.path.join(DATA_DIR, "val_encoded_imputed.csv")
OUT_TEST_PATH = os.path.join(DATA_DIR, "test_encoded_imputed.csv")


def apply_knn_imputation(k=13):
    print("=" * 60)
    print(f"🚀 Starte kNN-Imputation (k={k})")
    print("=" * 60)

    # =========================================================
    # 2. DATEN LADEN
    # =========================================================
    print("Lade OHE-Dateien (Train, Val, Test)...")
    if not os.path.exists(TRAIN_PATH) or not os.path.exists(VAL_PATH) or not os.path.exists(TEST_PATH):
        print("❌ Fehler: Eine oder mehrere _ohe.csv Dateien fehlen. Wurde das OHE-Notebook ausgeführt?")
        return

    train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
    val_df = pd.read_csv(VAL_PATH, low_memory=False)
    test_df = pd.read_csv(TEST_PATH, low_memory=False)

    print(f"\nFehlende Werte VOR Imputation (Trainingsdaten):")
    missing_counts = train_df.isnull().sum()
    print(missing_counts[missing_counts > 0].to_dict())

    # Target (order) abtrennen, damit es nicht skaliert/imputiert wird
    y_train = train_df['order']
    X_train = train_df.drop(columns=['order'])

    y_val = val_df['order']
    X_val = val_df.drop(columns=['order'])

    y_test = test_df['order']
    X_test = test_df.drop(columns=['order'])

    # =========================================================
    # 3. SKALIEREN (Kritisch für kNN Distanzen!)
    # =========================================================
    print("\nSkaliere die Daten für die kNN-Distanzberechnung...")
    scaler = StandardScaler()
    
    # Fit NUR auf Trainingsdaten, transformiere alle drei
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # =========================================================
    # 4. DIE IMPUTATION
    # =========================================================
    print(f"\nBerechne fehlende Werte mit kNN (k={k}). Das kann einen Moment dauern...")
    start_time = time.time()

    imputer = KNNImputer(n_neighbors=k)
    
    # Fit NUR auf Trainingsdaten, imputiere alle drei
    X_train_imputed_scaled = imputer.fit_transform(X_train_scaled)
    X_val_imputed_scaled = imputer.transform(X_val_scaled)
    X_test_imputed_scaled = imputer.transform(X_test_scaled)

    elapsed = time.time() - start_time
    print(f"✅ Imputation abgeschlossen in {elapsed:.2f} Sekunden.")

    # =========================================================
    # 5. ENTSKALIEREN UND EXPORTIEREN
    # =========================================================
    print("\nStelle die ursprünglichen Preis-Skalen wieder her...")
    X_train_imputed = scaler.inverse_transform(X_train_imputed_scaled)
    X_val_imputed = scaler.inverse_transform(X_val_imputed_scaled)
    X_test_imputed = scaler.inverse_transform(X_test_imputed_scaled)

    # Zurück in Pandas DataFrames verwandeln (Spaltennamen von X_train übernehmen)
    feature_cols = X_train.columns
    train_imputed_df = pd.DataFrame(X_train_imputed, columns=feature_cols)
    val_imputed_df = pd.DataFrame(X_val_imputed, columns=feature_cols)
    test_imputed_df = pd.DataFrame(X_test_imputed, columns=feature_cols)

    # Target (order) wieder ankleben
    train_imputed_df['order'] = y_train.values
    val_imputed_df['order'] = y_val.values
    test_imputed_df['order'] = y_test.values

    print("\nSpeichere die neuen, vollständig lückenlosen Dateien...")
    train_imputed_df.to_csv(OUT_TRAIN_PATH, index=False)
    val_imputed_df.to_csv(OUT_VAL_PATH, index=False)
    test_imputed_df.to_csv(OUT_TEST_PATH, index=False)

    print("✅ Alle Dateien erfolgreich gespeichert!")
    print(f"Train: {OUT_TRAIN_PATH}")
    print(f"Val:   {OUT_VAL_PATH}")
    print(f"Test:  {OUT_TEST_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    # k=13 als Default, wie im Projekt-Briefing festgelegt
    apply_knn_imputation(k=13)