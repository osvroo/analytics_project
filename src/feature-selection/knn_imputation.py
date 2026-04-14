import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
import os

# ── Pfade ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")


def apply_knn_imputation(k=5):
    """
    Lädt die fertig bereinigten Dateien train_encoded.csv und test_encoded.csv,
    füllt fehlende Werte (NaNs) mittels kNN-Imputation auf und speichert sie
    als train_encoded_kNN.csv und test_encoded_kNN.csv ab.
    """
    print("\n" + "=" * 60)
    print(f"Starte kNN-Imputation (k={k}) für bestehende Dateien")
    print("=" * 60)

    # Pfade definieren
    train_path = os.path.join(DATA_DIR, "train_encoded.csv")
    test_path = os.path.join(DATA_DIR, "test_encoded.csv")

    # Prüfen, ob die Dateien existieren
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(
            f" Fehler: Die Dateien train_encoded.csv und/oder test_encoded.csv wurden in '{DATA_DIR}' nicht gefunden.")
        return

    # 1. Daten laden
    print("Lade train_encoded.csv und test_encoded.csv...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    TARGET = "order"

    # Features (X) und Zielvariable (y) trennen
    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    # Info über fehlende Werte anzeigen
    missing_train = X_train.isnull().sum()
    print(f"\nFehlende Werte VOR Imputation (Trainingsdaten):")
    print(missing_train[missing_train > 0].to_dict())

    columns = X_train.columns

    # 2. Skalieren (StandardScaler)
    # WICHTIG: kNN berechnet Distanzen. Wenn eine Spalte Werte von 1-10 und
    # eine andere von 1000-100000 hat, dominiert letztere die Distanz.
    print("\nSkaliere die Daten für die kNN-Distanzberechnung...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. kNN-Imputation
    print(f"Führe kNN-Imputation durch (n_neighbors={k}). Das kann einen Moment dauern...")
    imputer = KNNImputer(n_neighbors=k)
    # Fit & Transform auf Train, nur Transform auf Test (um Data Leakage zu vermeiden)
    X_train_imputed = imputer.fit_transform(X_train_scaled)
    X_test_imputed = imputer.transform(X_test_scaled)

    # 4. Zurückskalieren auf die Originalwerte
    print("Skaliere die Daten zurück auf die Originalwerte...")
    X_train_final = pd.DataFrame(scaler.inverse_transform(X_train_imputed), columns=columns)
    X_test_final = pd.DataFrame(scaler.inverse_transform(X_test_imputed), columns=columns)

    # 5. Target-Spalte ('order') wieder anhängen
    X_train_final[TARGET] = y_train.values
    X_test_final[TARGET] = y_test.values

    # 6. Speichern
    out_train_path = os.path.join(DATA_DIR, "train_encoded_kNN.csv")
    out_test_path = os.path.join(DATA_DIR, "test_encoded_kNN.csv")

    X_train_final.to_csv(out_train_path, index=False)
    X_test_final.to_csv(out_test_path, index=False)

    # Abschlussprüfung
    remaining_missing = X_train_final.isnull().sum().sum()
    print(f"\n✅ Vorgang abgeschlossen! Fehlende Werte NACH Imputation: {remaining_missing}")
    print(f"Die neuen Dateien wurden gespeichert unter:")
    print(f"   - {out_train_path}")
    print(f"   - {out_test_path}")
    print("=" * 60)


if __name__ == "__main__":
    apply_knn_imputation(k=13)