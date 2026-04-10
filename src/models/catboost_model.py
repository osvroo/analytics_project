import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score
import os

# 1. Pfade setzen (wie bei deinen anderen Skripten)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

train_path = os.path.join(DATA_DIR, "train_encoded_v3.csv")
test_path = os.path.join(DATA_DIR, "test_encoded_v3.csv")

print("Lade vorbereitete V3-Daten...")
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# 2. Features und Target trennen
X_train = train_df.drop(columns=['order'])
y_train = train_df['order']

X_test = test_df.drop(columns=['order'])
y_test = test_df['order']

# 3. CatBoost Modell initialisieren
# CatBoost ist von Haus aus sehr gut gegen Overfitting geschützt (durch symmetrische Bäume)
model = CatBoostClassifier(
    iterations=500,          # Anzahl der Bäume (ähnlich n_estimators)
    learning_rate=0.05,      # Lerngeschwindigkeit
    depth=5,                 # Tiefe der Bäume
    eval_metric='AUC',       # Wir optimieren direkt auf den ROC-AUC Score
    random_seed=42,
    verbose=100              # Gibt nur jeden 100. Baum in der Konsole aus (verhindert Spam)
)

# 4. Training (mit Early Stopping!)
print("\nStarte Training mit CatBoost...")
# Wir übergeben X_test als "eval_set". Wenn sich das Modell 50 Runden lang
# auf den Testdaten nicht mehr verbessert, stoppt es automatisch!
model.fit(
    X_train, y_train,
    eval_set=(X_test, y_test),
    early_stopping_rounds=50
)
print("Training abgeschlossen!\n")

# 5. Vorhersagen treffen (Wir brauchen die WAHRSCHEINLICHKEITEN!)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# ==========================================
# 6. THRESHOLD OPTIMIERUNG FÜR CATBOOST
# ==========================================
# Teste hier z.B. 0.60 für mehr Präzision oder 0.40 für mehr Recall
custom_threshold = 0.45

# Wenn Wahrscheinlichkeit >= Threshold, dann 1, sonst 0
y_pred_custom = (y_pred_proba >= custom_threshold).astype(int)

# 7. Auswertung mit neuem Threshold
print("=" * 50)
print(f"ERGEBNISSE CATBOOST (Strenger Threshold: {custom_threshold})")
print("=" * 50)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_custom))

print("\nKlassifikationsbericht:")
print(classification_report(y_test, y_pred_custom))

from sklearn.metrics import roc_auc_score
print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
print("=" * 50)
