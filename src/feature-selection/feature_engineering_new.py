"""
Feature Engineering – Target Encoding + Balanced Sampling (50/50)
=================================================================
Dieses Skript erstellt zwei Varianten der Trainings-/Testdaten:

  v2: Originales 75/25 Sampling + Target Encoding (manufacturer, group, category)
  v3: Balanced 50/50 Sampling + vollständige Pipeline + Target Encoding

Für v3 wird die gesamte Datenaufbereitung (Bereinigung, Feature Engineering,
One-Hot-Encoding, Target Encoding) von Grund auf durchgeführt, damit das
50/50-Sample konsistent verarbeitet wird.

Ausführung:
    python src/feature-selection/feature_engineering_new.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import os

# ── Pfade ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")


# ══════════════════════════════════════════════════════════════════════════════
# HILFSFUNKTIONEN
# ══════════════════════════════════════════════════════════════════════════════

def target_encode(train_series, test_series, y_train, smoothing=20):
    """
    Target Encoding mit Smoothing (Bayesian Mean).

    Formel:
      encoded = (count * mean + smoothing * global_mean) / (count + smoothing)
    """
    global_mean = y_train.mean()

    stats = pd.DataFrame({
        "mean": y_train.groupby(train_series).mean(),
        "count": y_train.groupby(train_series).count(),
    })

    stats["encoded"] = (
        (stats["count"] * stats["mean"] + smoothing * global_mean)
        / (stats["count"] + smoothing)
    )

    train_encoded = train_series.map(stats["encoded"]).fillna(global_mean)
    test_encoded = test_series.map(stats["encoded"]).fillna(global_mean)

    return train_encoded, test_encoded


def parse_content(x):
    """Parst den content-String in eine Zahl (z.B. '10X20' → 200.0)."""
    try:
        if pd.isna(x):
            return np.nan
        x = str(x).upper().strip()
        if "X" in x:
            parts = x.split("X")
            return float(parts[0]) * float(parts[1])
        else:
            return float(x)
    except:
        return np.nan


def load_raw_data():
    """Lädt train.csv + items.csv und führt den Left Join durch."""
    items = pd.read_csv(os.path.join(DATA_DIR, "items.csv"), sep="|", na_values=["", "NA"])
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), sep="|", na_values=["", "NA"])

    items["pid"] = pd.to_numeric(items["pid"], errors="coerce").astype("Int64")
    train_raw["pid"] = pd.to_numeric(train_raw["pid"], errors="coerce").astype("Int64")

    full_data = train_raw.merge(items, on="pid", how="left")
    print(f"Rohdaten geladen: {full_data.shape[0]} Zeilen, {full_data.shape[1]} Spalten")
    return full_data


def clean_and_engineer(df):
    """
    Datenbereinigung und Feature Engineering.
    (Identisch zur Pipeline im Notebook)
    """
    # Spalten entfernen
    df = df.drop(columns=["lineID", "pid", "click", "basket", "revenue"], errors="ignore")

    # pharmForm bereinigen
    df["pharmForm"] = df["pharmForm"].astype(str).str.strip().str.upper()
    df["pharmForm"] = df["pharmForm"].replace("NAN", np.nan)
    df["pharmForm"] = df["pharmForm"].fillna("UNKNOWN")

    # category bereinigen
    df["category"] = df["category"].fillna("UNKNOWN")

    # campaignIndex bereinigen
    df["campaignIndex"] = df["campaignIndex"].fillna("NoCampaign")
    df["campaignIndex"] = df["campaignIndex"].astype(str).str.strip()

    # competitorPrice: 0 → NaN
    df["competitorPrice"] = df["competitorPrice"].replace(0, np.nan)

    # unit bereinigen
    df["unit"] = df["unit"].astype(str).str.strip().str.upper()

    # content parsen
    df["content_clean"] = df["content"].apply(parse_content)

    # 7-Tages-Zyklus
    df["day_of_week"] = df["day"] % 7

    # unit + content standardisieren
    df["unit_std"] = df["unit"]
    df["content_std"] = df["content_clean"]

    for unit_from, unit_to, factor in [("L", "ML", 1000), ("KG", "G", 1000), ("M", "CM", 100)]:
        mask = df["unit"] == unit_from
        df.loc[mask, "content_std"] = df.loc[mask, "content_clean"] * factor
        df.loc[mask, "unit_std"] = unit_to

    # Preisdifferenzen
    df["price_diff_rrp"] = df["price"] - df["rrp"]
    df["hasCompetition"] = np.where(df["competitorPrice"].notna(), 1, 0)
    df["price_diff_competitor"] = np.where(
        df["hasCompetition"] == 1, df["price"] - df["competitorPrice"], np.nan
    )

    # Relative Differenzen
    df["price_diff_relative"] = 0.0
    mask_comp = df["competitorPrice"] > 0
    df.loc[mask_comp, "price_diff_relative"] = (
        (df.loc[mask_comp, "price"] - df.loc[mask_comp, "competitorPrice"])
        / df.loc[mask_comp, "competitorPrice"]
    )

    df["price_diff_rrp_relative"] = 0.0
    mask_rrp = df["rrp"] > 0
    df.loc[mask_rrp, "price_diff_rrp_relative"] = (
        (df.loc[mask_rrp, "price"] - df.loc[mask_rrp, "rrp"])
        / df.loc[mask_rrp, "rrp"]
    )

    # Nicht mehr benötigte Spalten entfernen (VOR pharmForm-Merge, da "category"
    # sonst mit der Mapping-Spalte kollidiert)
    df = df.drop(columns=[
        "content", "content_clean", "unit", "day", "rrp",
        "manufacturer", "group", "category"
    ], errors="ignore")

    # pharmForm gruppieren
    mapping_path = os.path.join(DATA_DIR, "pharmForm_categories.csv")
    if os.path.exists(mapping_path):
        mapping = pd.read_csv(mapping_path, encoding="utf-8-sig")
        df = df.merge(mapping, how="left", left_on="pharmForm", right_on="code")
        df = df.rename(columns={"category": "pharmForm_grouped"})
        df["pharmForm_grouped"] = df["pharmForm_grouped"].fillna("OTHER")
        df = df.drop(columns=["code", "pharmForm"], errors="ignore")
    else:
        df["pharmForm_grouped"] = df["pharmForm"]
        df = df.drop(columns=["pharmForm"], errors="ignore")

    return df


def one_hot_encode(X_train, X_test):
    """One-Hot-Encoding für kategoriale Spalten."""
    categorical_features = [
        "availability", "salesIndex", "campaignIndex",
        "unit_std", "day_of_week", "pharmForm_grouped"
    ]

    # Nur vorhandene Spalten verwenden
    categorical_features = [c for c in categorical_features if c in X_train.columns]

    X_train[categorical_features] = X_train[categorical_features].astype(str)
    X_test[categorical_features] = X_test[categorical_features].astype(str)

    preprocessor = ColumnTransformer(
        transformers=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ],
        remainder="passthrough"
    )

    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    clean_names = [name.split("__")[-1] for name in feature_names]

    return (
        pd.DataFrame(X_train_enc, columns=clean_names),
        pd.DataFrame(X_test_enc, columns=clean_names),
    )


# ══════════════════════════════════════════════════════════════════════════════
# V2: Originales 75/25 Sampling + Target Encoding
# ══════════════════════════════════════════════════════════════════════════════

def create_v2(full_data):
    """Erstellt v2-Daten: 75/25 Sampling + Target Encoding."""
    print("\n" + "=" * 60)
    print("V2: 75/25 Sampling + Target Encoding")
    print("=" * 60)

    # Sample: 1%, 75/25
    n_total = int(len(full_data) * 0.01)
    n_order_1 = int(n_total * 0.25)
    n_order_0 = n_total - n_order_1

    sample_1 = full_data[full_data["order"] == 1].sample(n=n_order_1, random_state=42)
    sample_0 = full_data[full_data["order"] == 0].sample(n=n_order_0, random_state=42)
    sample_df = pd.concat([sample_1, sample_0]).sample(frac=1, random_state=42).reset_index(drop=True)

    # Target Encoding VOR dem Cleaning (braucht manufacturer, group, category)
    train_split, test_split = train_test_split(
        sample_df, test_size=0.2, random_state=42, stratify=sample_df["order"]
    )
    train_split = train_split.reset_index(drop=True)
    test_split = test_split.reset_index(drop=True)

    # Target Encoding auf Rohspalten
    y_train = train_split["order"]
    te_cols = {}
    for feat in ["manufacturer", "group", "category"]:
        train_s = train_split[feat].astype(str).fillna("UNKNOWN")
        test_s = test_split[feat].astype(str).fillna("UNKNOWN")
        te_train, te_test = target_encode(train_s, test_s, y_train, smoothing=20)
        te_cols[f"{feat}_target_enc"] = (te_train, te_test)

    # Bestehende encoded-Daten laden und Target Encoding anhängen
    train_encoded = pd.read_csv(os.path.join(DATA_DIR, "train_encoded.csv"))
    test_encoded = pd.read_csv(os.path.join(DATA_DIR, "test_encoded.csv"))

    for col_name, (te_train, te_test) in te_cols.items():
        train_encoded[col_name] = te_train.values
        test_encoded[col_name] = te_test.values

    train_encoded.to_csv(os.path.join(DATA_DIR, "train_encoded_v2.csv"), index=False)
    test_encoded.to_csv(os.path.join(DATA_DIR, "test_encoded_v2.csv"), index=False)

    print(f"  Train: {train_encoded.shape}  |  Test: {test_encoded.shape}")
    print(f"  Klassenverteilung Train: {dict(train_encoded['order'].value_counts(normalize=True).round(3))}")
    print(f"  Gespeichert: train_encoded_v2.csv, test_encoded_v2.csv")


# ══════════════════════════════════════════════════════════════════════════════
# V3: Balanced 50/50 Sampling + Komplette Pipeline + Target Encoding
# ══════════════════════════════════════════════════════════════════════════════

def create_v3(full_data):
    """Erstellt v3-Daten: 50/50 Balanced Sampling + komplette Pipeline."""
    print("\n" + "=" * 60)
    print("V3: 50/50 Balanced Sampling + Target Encoding")
    print("=" * 60)

    # ── Balanced Sampling: 50/50 ──────────────────────────────────────────
    df_order_1 = full_data[full_data["order"] == 1]
    df_order_0 = full_data[full_data["order"] == 0]

    # Gleiche Anzahl: 1% der Gesamtdaten, aber 50/50 aufgeteilt
    n_total = int(len(full_data) * 0.01)
    n_per_class = n_total // 2

    sample_1 = df_order_1.sample(n=n_per_class, random_state=42)
    sample_0 = df_order_0.sample(n=n_per_class, random_state=42)
    sample_df = pd.concat([sample_1, sample_0]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"  Sample: {sample_df.shape[0]} Zeilen (50/50)")
    print(f"  Verteilung: {dict(sample_df['order'].value_counts())}")

    # ── Train/Test Split ──────────────────────────────────────────────────
    train_split, test_split = train_test_split(
        sample_df, test_size=0.2, random_state=42, stratify=sample_df["order"]
    )
    train_split = train_split.reset_index(drop=True)
    test_split = test_split.reset_index(drop=True)

    print(f"  Train: {train_split.shape[0]}  |  Test: {test_split.shape[0]}")

    # ── Target Encoding VOR dem Cleaning ──────────────────────────────────
    y_train = train_split["order"]
    te_cols = {}
    for feat in ["manufacturer", "group", "category"]:
        train_s = train_split[feat].astype(str).fillna("UNKNOWN")
        test_s = test_split[feat].astype(str).fillna("UNKNOWN")
        te_train, te_test = target_encode(train_s, test_s, y_train, smoothing=20)
        te_cols[f"{feat}_target_enc"] = (te_train, te_test)
        print(f"    {feat}_target_enc  mean(train)={te_train.mean():.4f}  mean(test)={te_test.mean():.4f}")

    # ── Datenbereinigung + Feature Engineering ────────────────────────────
    train_clean = clean_and_engineer(train_split.copy())
    test_clean = clean_and_engineer(test_split.copy())

    # ── Features / Target trennen ─────────────────────────────────────────
    X_train = train_clean.drop(columns=["order"])
    y_train = train_clean["order"]
    X_test = test_clean.drop(columns=["order"])
    y_test = test_clean["order"]

    # ── One-Hot-Encoding ──────────────────────────────────────────────────
    X_train_enc, X_test_enc = one_hot_encode(X_train, X_test)

    # ── Target Encoding Spalten anhängen ──────────────────────────────────
    for col_name, (te_train, te_test) in te_cols.items():
        X_train_enc[col_name] = te_train.values
        X_test_enc[col_name] = te_test.values

    # ── Target wieder anhängen ────────────────────────────────────────────
    X_train_enc["order"] = y_train.values
    X_test_enc["order"] = y_test.values

    # ── Speichern ─────────────────────────────────────────────────────────
    train_path = os.path.join(DATA_DIR, "train_encoded_v3.csv")
    test_path = os.path.join(DATA_DIR, "test_encoded_v3.csv")

    X_train_enc.to_csv(train_path, index=False)
    X_test_enc.to_csv(test_path, index=False)

    print(f"\n  Train: {X_train_enc.shape}  |  Test: {X_test_enc.shape}")
    print(f"  Klassenverteilung Train: {dict(X_train_enc['order'].value_counts(normalize=True).round(3))}")
    print(f"  Gespeichert: train_encoded_v3.csv, test_encoded_v3.csv")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Feature Engineering: Target Encoding + Balanced Sampling")
    print("=" * 60)

    full_data = load_raw_data()

    create_v2(full_data)
    create_v3(full_data)

    print("\n" + "=" * 60)
    print("Fertig!")
    print("  v2: train_encoded_v2.csv / test_encoded_v2.csv  (75/25)")
    print("  v3: train_encoded_v3.csv / test_encoded_v3.csv  (50/50)")
    print("=" * 60)
