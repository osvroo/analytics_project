import pandas as pd
import os
from sklearn.experimental import enable_iterative_imputer  # Muss zwingend vor dem nächsten Import stehen!
from sklearn.impute import IterativeImputer
from lightgbm import LGBMRegressor

# ── Pfade ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")


def apply_fast_lgbm_imputation():
    """
    Lädt train_encoded.csv und test_encoded.csv, füllt fehlende Werte
    mit einem rasend schnellen LightGBM-Imputer auf (nutzt alle CPU-Kerne)
    und speichert sie als _imputed.csv ab.
    """
    print("\n" + "=" * 60)
    print("🚀 Starte extrem schnelle LightGBM-Imputation (Multicore CPU)")
    print("=" * 60)

    train_path = os.path.join(DATA_DIR, "train_encoded.csv")
    test_path = os.path.join(DATA_DIR, "test_encoded.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"❌ Fehler: Dateien in '{DATA_DIR}' nicht gefunden.")
        return

    print("Lade Dateien...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    TARGET = "order"
    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    missing_train = X_train.isnull().sum()
    print(f"\nFehlende Werte VOR Imputation (Train):")
    print(missing_train[missing_train > 0].to_dict())

    columns = X_train.columns

    # 1. Imputer Setup
    # Wir nutzen LightGBM als Schätzer. n_jobs=-1 zwingt ihn, alle deine CPU-Kerne zu nutzen!
    print("\nTrainiere LightGBM-Modelle für die fehlenden Spalten...")
    lgbm_estimator = LGBMRegressor(
        n_estimators=50,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )

    # max_iter=10 reicht völlig für E-Commerce Daten
    imputer = IterativeImputer(
        estimator=lgbm_estimator,
        max_iter=10,
        random_state=42
    )

    # 2. Imputation durchführen (Kein Skalieren nötig für LightGBM!)
    print("Fülle fehlende Werte auf (das geht jetzt sehr schnell)...")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    # 3. Zurück in DataFrames und Target anhängen
    X_train_final = pd.DataFrame(X_train_imputed, columns=columns)
    X_test_final = pd.DataFrame(X_test_imputed, columns=columns)
    X_train_final[TARGET] = y_train.values
    X_test_final[TARGET] = y_test.values

    # 4. Speichern
    out_train_path = os.path.join(DATA_DIR, "train_encoded_imputed.csv")
    out_test_path = os.path.join(DATA_DIR, "test_encoded_imputed.csv")

    X_train_final.to_csv(out_train_path, index=False)
    X_test_final.to_csv(out_test_path, index=False)

    remaining = X_train_final.isnull().sum().sum()
    print(f"\n✅ Vorgang abgeschlossen! Fehlende Werte NACH Imputation: {remaining}")
    print(f"Gespeichert unter:")
    print(f"   - {out_train_path}")
    print(f"   - {out_test_path}")
    print("=" * 60)


if __name__ == "__main__":
    apply_fast_lgbm_imputation()