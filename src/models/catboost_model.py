import pandas as pd
import os
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ── 1. PFADE DEFINIEREN ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# Wir laden die Dateien, die durch den kNN-Imputer erstellt wurden
TRAIN_FILE = os.path.join(DATA_DIR, "train_encoded_kNN.csv")
TEST_FILE = os.path.join(DATA_DIR, "test_encoded_kNN.csv")


def run_catboost_final():
    print("=" * 60)
    print("🚀 Starte CatBoost Champion-Modell (kNN-Daten)")
    print("=" * 60)

    # ── 2. DATEN LADEN ───────────────────────────────────────────────────────
    if not os.path.exists(TRAIN_FILE):
        print(f"❌ Fehler: Datei {TRAIN_FILE} nicht gefunden!")
        return

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df.drop(columns=['order'])
    y_train = train_df['order']
    X_test = test_df.drop(columns=['order'])
    y_test = test_df['order']

    # ── 3. MODELL INITIALISIEREN ─────────────────────────────────────────────
    # Da CatBoost auf CPU sehr effizient ist, nutzen wir thread_count=-1
    model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.05,
        depth=9,
        eval_metric='AUC',
        random_seed=42,
        verbose=100,
        thread_count=-1  # Nutzt alle verfügbaren CPU-Kerne
    )

    # ── 4. TRAINING ──────────────────────────────────────────────────────────
    print("\nTraining läuft...")
    model.fit(
        X_train, y_train,
        eval_set=(X_test, y_test),
        #early_stopping_rounds=50
    )

    # ── 5. VORHERSAGEN MIT OPTIMALEM THRESHOLD ───────────────────────────────

    custom_threshold = 0.23
    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred_custom = (y_probs >= custom_threshold).astype(int)

    # ── 6. AUSWERTUNG ────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print(f"ERGEBNISSE (Threshold: {custom_threshold})")
    print("=" * 50)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_custom))
    print("\nKlassifikationsbericht:")
    print(classification_report(y_test, y_pred_custom))
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_probs):.4f}")

    # ── 7. FEATURE IMPORTANCE PLOT ───────────────────────────────────────────
    importance_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.get_feature_importance()
    }).sort_values(by='importance', ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=importance_df.head(15), palette='viridis', hue='feature', legend=False)
    plt.title(f'Top 15 Features - CatBoost (Threshold {custom_threshold})')
    plt.tight_layout()

    plot_path = os.path.join(BASE_DIR, "catboost_importance_kNN.png")
    plt.savefig(plot_path)
    print(f"\n✅ Plot gespeichert unter: {plot_path}")

    # ── 8. MODELL SPEICHERN ──────────────────────────────────────────────────
    model_path = os.path.join(BASE_DIR, "catboost_champion_kNN.cbm")
    model.save_model(model_path)
    print(f"✅ Modell gespeichert unter: {model_path}")
    print("=" * 60)


if __name__ == "__main__":
    run_catboost_final()