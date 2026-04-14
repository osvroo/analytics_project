import pandas as pd
import os
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ── 1. PFADE DEFINIEREN ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# Wir nutzen die aufbereiteten Daten aus dem IterativeImputer (LightGBM)
TRAIN_FILE = os.path.join(DATA_DIR, "train_encoded_kNN.csv")
TEST_FILE = os.path.join(DATA_DIR, "test_encoded_kNN.csv")


def run_lightgbm_final():
    print("=" * 60)
    print("🚀 Starte LightGBM Champion-Modell (Imputed Daten)")
    print("=" * 60)

    # ── 2. DATEN LADEN ───────────────────────────────────────────────────────
    if not os.path.exists(TRAIN_FILE) or not os.path.exists(TEST_FILE):
        print(f"❌ Fehler: Imputed-Dateien in {DATA_DIR} nicht gefunden!")
        return

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df.drop(columns=['order'])
    y_train = train_df['order']
    X_test = test_df.drop(columns=['order'])
    y_test = test_df['order']

    # ── 3. MODELL INITIALISIEREN ─────────────────────────────────────────────
    model = lgb.LGBMClassifier(
        objective='binary',
        n_estimators=500,
        learning_rate=0.05,
        #max_depth=5,
        num_leaves=63,
        #min_child_samples=50,
        #subsample=0.8,
        #colsample_bytree=0.8,
        #random_state=42,
        n_jobs=-1,  # Volle CPU-Power
        verbose=-1
    )

    # ── 4. TRAINING ──────────────────────────────────────────────────────────
    print("\nTraining läuft...")
    model.fit(X_train, y_train)

    # ── 5. VORHERSAGEN MIT OPTIMALEM THRESHOLD ───────────────────────────────
    custom_threshold = 0.23
    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred_custom = (y_probs >= custom_threshold).astype(int)

    # ── 6. AUSWERTUNG ────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print(f"ERGEBNISSE LightGBM (Threshold: {custom_threshold})")
    print("=" * 50)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_custom))
    print("\nKlassifikationsbericht:")
    print(classification_report(y_test, y_pred_custom))
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_probs):.4f}")

    # ── 7. FEATURE IMPORTANCE PLOT ───────────────────────────────────────────
    importance_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values(by='importance', ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=importance_df.head(15), palette='viridis', hue='feature',
                legend=False)
    plt.title(f'Top 15 Features - LightGBM (Imputed Daten)')
    plt.tight_layout()

    plot_path = os.path.join(BASE_DIR, "lightgbm_importance_imputed.png")
    plt.savefig(plot_path, dpi=300)
    print(f"\n✅ Plot gespeichert unter: {plot_path}")

    # ── 8. MODELL SPEICHERN ──────────────────────────────────────────────────
    model_path = os.path.join(BASE_DIR, "lightgbm_champion_imputed.pkl")
    joblib.dump(model, model_path)
    print(f"✅ Modell gespeichert unter: {model_path}")
    print("=" * 60)


if __name__ == "__main__":
    run_lightgbm_final()