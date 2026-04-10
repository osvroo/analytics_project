"""
Gradient Boosting Classifier – Pharma Order Prediction
=======================================================
Dieses Skript trainiert ein Gradient Boosting Modell auf den
vorbereiteten (One-Hot-kodierten) Trainings- und Testdaten und
gibt Metriken, Confusion Matrix, ROC-Kurve und Feature Importance aus.

Ausführung:
    python src/models/gradient_boosting.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
import matplotlib.pyplot as plt
import warnings
import os

warnings.filterwarnings("ignore")

# ── Pfade ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── 1. Daten laden ───────────────────────────────────────────────────────────
def load_data():
    """Trainings- und Testdaten laden und fehlende Werte auffüllen."""
    # Priorität: v3 (50/50 balanced) → v2 (75/25 + Target Enc) → v1 (Original)
    v3_train = os.path.join(DATA_DIR, "train_encoded_v3.csv")
    v3_test = os.path.join(DATA_DIR, "test_encoded_v3.csv")
    v2_train = os.path.join(DATA_DIR, "train_encoded_v2.csv")
    v2_test = os.path.join(DATA_DIR, "test_encoded_v2.csv")

    if os.path.exists(v3_train) and os.path.exists(v3_test):
        print("Lade v3-Daten (50/50 balanced + Target Encoding)...\n")
        train_df = pd.read_csv(v3_train)
        test_df = pd.read_csv(v3_test)
    elif os.path.exists(v2_train) and os.path.exists(v2_test):
        print("Lade v2-Daten (75/25 + Target Encoding)...\n")
        train_df = pd.read_csv(v2_train)
        test_df = pd.read_csv(v2_test)
    else:
        print("Lade Originaldaten (v1)...\n")
        train_df = pd.read_csv(os.path.join(DATA_DIR, "train_encoded.csv"))
        test_df = pd.read_csv(os.path.join(DATA_DIR, "test_encoded.csv"))

    TARGET = "order"

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    # Fehlende Werte mit Median auffüllen (competitorPrice, price_diff_competitor)
    for col in X_train.columns:
        if X_train[col].isnull().any():
            median_val = X_train[col].median()
            X_train[col] = X_train[col].fillna(median_val)
            X_test[col] = X_test[col].fillna(median_val)

    print(f"Trainingsdaten:   {X_train.shape}")
    print(f"Testdaten:        {X_test.shape}")
    print(f"Klassenverteilung (Train):")
    print(y_train.value_counts(normalize=True).round(3))
    print()

    return X_train, X_test, y_train, y_test


# ── 2. Modell trainieren ─────────────────────────────────────────────────────
def train_model(X_train, y_train):
    """
    Gradient Boosting Classifier trainieren.

    Wichtigste Hyperparameter:
      n_estimators   – Anzahl der Bäume (mehr = besser, aber langsamer)
      learning_rate  – Schrittgrösse je Baum (niedrig = stabiler, braucht mehr Bäume)
      max_depth      – Tiefe jedes Baums (3–5 typisch für GB)
      subsample      – Anteil der Trainingsdaten je Baum (verhindert Overfitting)
    """
    gb_model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        min_samples_leaf=20,
        random_state=42,
    )

    gb_model.fit(X_train, y_train)
    print("Modell erfolgreich trainiert!\n")
    return gb_model


# ── 3. Bewertung ─────────────────────────────────────────────────────────────
def evaluate_model(gb_model, X_test, y_test):
    """Vorhersage mit Standard-Threshold (0.5), Metriken, Confusion Matrix und ROC-Kurve."""
    y_pred = gb_model.predict(X_test)
    y_pred_proba = gb_model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    acc = accuracy_score(y_test, y_pred)

    print("=" * 55)
    print("GRADIENT BOOSTING – Ergebnisse auf Testdaten")
    print("=" * 55)
    print(f"\nROC-AUC Score:      {roc_auc:.4f}")
    print(f"Accuracy:           {acc:.4f}  ({acc*100:.1f}%)")
    print("\nKlassifikationsbericht:")
    print(classification_report(y_test, y_pred, target_names=["Kein Kauf (0)", "Kauf (1)"]))

    # ── Plots ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Kein Kauf", "Kauf"])
    disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title("Confusion Matrix", fontsize=13, fontweight="bold")

    # ROC-Kurve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    axes[1].plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC Kurve (AUC = {roc_auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.5, label="Zufallsklassifizierer")

    axes[1].set_xlabel("False Positive Rate", fontsize=11)
    axes[1].set_ylabel("True Positive Rate", fontsize=11)
    axes[1].set_title("ROC-Kurve", fontsize=13, fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "gb_evaluation.png")
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Plot gespeichert unter {save_path}\n")

    return y_pred, y_pred_proba, roc_auc


# ── 4. Feature Importance ────────────────────────────────────────────────────
def plot_feature_importance(gb_model, X_train):
    """Top 15 wichtigste Features visualisieren."""
    feature_importances = pd.Series(
        gb_model.feature_importances_, index=X_train.columns
    ).sort_values(ascending=False)

    top15 = feature_importances.head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    top15.plot(kind="barh", ax=ax, color="steelblue", edgecolor="white")
    ax.invert_yaxis()
    ax.set_title("Top 15 wichtigste Features (Gradient Boosting)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature Importance", fontsize=11)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "gb_feature_importance.png")
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Plot gespeichert unter {save_path}\n")

    print("Top 10 Features:")
    print(feature_importances.head(10).round(4).to_string())

    return feature_importances


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    gb_model = train_model(X_train, y_train)
    evaluate_model(gb_model, X_test, y_test)
    plot_feature_importance(gb_model, X_train)