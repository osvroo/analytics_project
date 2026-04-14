import pandas as pd
import numpy as np
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

# ── 1. Pfade ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")


# ── 2. Hilfsfunktionen (Bereinigung) ──────────────────────────────────────────
def parse_content(x):
    try:
        if pd.isna(x): return np.nan
        x = str(x).upper().strip()
        if "X" in x:
            parts = x.split("X")
            return float(parts[0]) * float(parts[1])
        return float(x)
    except:
        return np.nan


def clean_and_prepare_for_knn_test(df):
    """Eine verschlankte Version deiner Bereinigung, optimiert für diesen kNN-Test."""
    df = df.drop(columns=["lineID", "pid", "click", "basket", "revenue"], errors="ignore")

    df["pharmForm"] = df["pharmForm"].astype(str).str.strip().str.upper().replace("NAN", np.nan).fillna("UNKNOWN")
    df["campaignIndex"] = df["campaignIndex"].fillna("NoCampaign").astype(str).str.strip()
    df["competitorPrice"] = df["competitorPrice"].replace(0, np.nan)  # Das ist unser Target für kNN!

    df["content_clean"] = df["content"].apply(parse_content)
    df["day_of_week"] = df["day"] % 7
    df["price_diff_rrp"] = df["price"] - df["rrp"]

    # Für diesen schnellen Test werfen wir extrem hochkardinale Spalten (Gruppen/Hersteller)
    # weg, da wir hier kein Target-Encoding machen wollen. Wir wollen nur das kNN für Preise testen.
    df = df.drop(columns=["content", "unit", "day", "rrp", "manufacturer", "group", "category"], errors="ignore")

    return df


# ── 3. Haupt-Test-Logik ───────────────────────────────────────────────────────
def run_knn_iteration_test():
    print("=" * 60)
    print("🔬 Starte kNN Parameter-Test (1% Sample)")
    print("=" * 60)

    # 1. Daten laden und mergen
    print("Lade Rohdaten...")
    items = pd.read_csv(os.path.join(DATA_DIR, "items.csv"), sep="|", na_values=["", "NA"])
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), sep="|", na_values=["", "NA"])

    items["pid"] = pd.to_numeric(items["pid"], errors="coerce").astype("Int64")
    train_raw["pid"] = pd.to_numeric(train_raw["pid"], errors="coerce").astype("Int64")

    full_data = train_raw.merge(items, on="pid", how="left")

    # 2. 1% Sample ziehen
    print("Ziehe 1% Sample der Daten...")
    sample_df = full_data.sample(frac=0.01, random_state=42).reset_index(drop=True)
    print(f"Sample-Größe: {sample_df.shape[0]} Zeilen")

    # 3. Bereinigen
    clean_df = clean_and_prepare_for_knn_test(sample_df)

    # 4. Train/Test Split für die Modell-Auswertung
    TARGET = "order"
    X = clean_df.drop(columns=[TARGET])
    y = clean_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. One-Hot-Encoding (damit kNN Distanzen berechnen kann)
    cat_features = ["availability", "salesIndex", "campaignIndex", "day_of_week", "pharmForm"]
    cat_features = [c for c in cat_features if c in X_train.columns]

    preprocessor = ColumnTransformer(
        transformers=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)],
        remainder="passthrough"
    )

    X_train_enc = pd.DataFrame(preprocessor.fit_transform(X_train))
    X_test_enc = pd.DataFrame(preprocessor.transform(X_test))

    # Fehlende Werte prüfen
    print(f"\nFehlende Werte im Sample: {X_train_enc.isnull().sum().sum()} NaNs")

    # =========================================================
    # 6. DER ITERATIVE kNN TEST
    # =========================================================
    k_values_to_test = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    results = []

    print("\n" + "-" * 50)
    print(f"{'k-Wert':<10} | {'Zeit (Imputation)':<20} | {'ROC-AUC Score':<15}")
    print("-" * 50)

    for k in k_values_to_test:
        start_time = time.time()

        # a) Skalieren (kritisch für kNN)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_enc)
        X_test_scaled = scaler.transform(X_test_enc)

        # b) Imputieren
        imputer = KNNImputer(n_neighbors=k)
        X_train_imputed = imputer.fit_transform(X_train_scaled)
        X_test_imputed = imputer.transform(X_test_scaled)

        impute_time = time.time() - start_time

        # c) Schnelles Test-Modell trainieren (LightGBM)
        # Wir nutzen ein kleines Modell, um zu sehen, ob die kNN-Daten Sinn machen
        model = lgb.LGBMClassifier(n_estimators=50, random_state=42, n_jobs=-1, verbose=-1)
        model.fit(X_train_imputed, y_train)

        # d) Evaluieren
        y_probs = model.predict_proba(X_test_imputed)[:, 1]
        auc_score = roc_auc_score(y_test, y_probs)

        results.append((k, auc_score))
        print(f"k = {k:<5}  | {impute_time:>16.2f} Sek | {auc_score:.4f}")

    # Bestes k finden
    best_k = max(results, key=lambda item: item[1])[0]
    print("-" * 50)
    print(f"🏆 Gewinner: k = {best_k} liefert die höchste Modell-Performance!")
    print("=" * 60)


if __name__ == "__main__":
    run_knn_iteration_test()