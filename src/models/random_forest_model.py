import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import optuna
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, f1_score
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 1. DATEN LADEN UND VORBEREITEN
# =========================================================

print("Lade Daten fuer das Training...")
train_df = pd.read_csv('../../data/train_encoded.csv', low_memory=False)
val_df = pd.read_csv('../../data/val_encoded.csv', low_memory=False)
test_df = pd.read_csv('../../data/test_encoded.csv', low_memory=False)

target = 'order'
y_train = train_df[target]
X_train = train_df.drop(columns=[target, 'quantity'], errors='ignore')

y_val = val_df[target]
X_val = val_df.drop(columns=[target, 'quantity'], errors='ignore')

y_test = test_df[target]
X_test = test_df.drop(columns=[target, 'quantity'], errors='ignore')

categorical_features = [
    "availability", "salesIndex", "campaignIndex",
    "unit_std", "day_of_week", "pharmForm_grouped",
    "manufacturer_grouped", "availability_trans"
]

print("Bereite Daten fuer den Random Forest vor (NaNs und Kategorien)...")
# Random Forest in sklearn kann nicht nativ mit NaNs umgehen
X_train = X_train.fillna(-999)
X_val = X_val.fillna(-999)
X_test = X_test.fillna(-999)

# Kategorien in numerische Codes umwandeln
for col in categorical_features:
    X_train[col] = X_train[col].astype("category")
    # Zuerst Kategorien von Train auf Val/Test uebertragen, dann in Codes umwandeln
    X_val[col] = pd.Categorical(X_val[col], categories=X_train[col].cat.categories).codes
    X_test[col] = pd.Categorical(X_test[col], categories=X_train[col].cat.categories).codes
    # Zuletzt auch Train in Codes umwandeln
    X_train[col] = X_train[col].cat.codes

# =========================================================
# 2. OPTUNA ZIELFUNKTION (RANDOM FOREST)
# =========================================================

def objective(trial):
    params = {
        "random_state": 42,
        # class_weight="balanced" passt die Gewichte automatisch an die Imbalance an
        "class_weight": "balanced",
        "n_jobs": -1,
        # Die Spanne bei n_estimators etwas kleiner halten, da RF speicherintensiv ist
        "n_estimators": trial.suggest_int("n_estimators", 50, 250),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 10, 50),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 30),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"])
    }

    model = RandomForestClassifier(**params)

    # Bei sklearn Random Forest gibt es kein eval_set oder early_stopping
    model.fit(X_train, y_train)

    preds = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, preds)

# =========================================================
# 3. OPTIMIERUNG UND TRAINING
# =========================================================

print("Starte Hyperparameter Optimierung mit Optuna...")
study = optuna.create_study(direction="maximize")
# Ein Random Forest benoetigt oft laenger zum Trainieren, 5 bis 10 Trials sind ein guter Start
study.optimize(objective, n_trials=5)

print("\nBeste gefundene Parameter:", study.best_params)

print("\nTrainiere finales Modell...")
best_params = study.best_params
best_params.update({
    "random_state": 42,
    "class_weight": "balanced",
    "n_jobs": -1
})

final_model = RandomForestClassifier(**best_params)
final_model.fit(X_train, y_train)

# =========================================================
# 4. THRESHOLD OPTIMIERUNG
# =========================================================

print("\nOptimiere Schwellenwert auf Validierungsdaten...")
y_val_pred_proba = final_model.predict_proba(X_val)[:, 1]
best_thresh = 0.5
best_f1 = 0

for thresh in np.arange(0.20, 0.60, 0.05):
    preds = (y_val_pred_proba > thresh).astype(int)
    score = f1_score(y_val, preds)
    if score > best_f1:
        best_f1 = score
        best_thresh = thresh

print(f"Bester gefundener Threshold: {round(best_thresh, 2)}")

# =========================================================
# 5. FINALE EVALUATION
# =========================================================

print("\nFuehre finale Evaluation auf den Testdaten aus...")
y_test_pred_proba = final_model.predict_proba(X_test)[:, 1]
y_pred_optimal = (y_test_pred_proba > best_thresh).astype(int)

print(f"Finaler AUC Score auf Testdaten: {round(roc_auc_score(y_test, y_test_pred_proba), 4)}")
print("\nConfusion Matrix auf Testdaten:\n")
print(confusion_matrix(y_test, y_pred_optimal))
print("\nKlassifikationsbericht auf Testdaten:\n")
print(classification_report(y_test, y_pred_optimal))

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": final_model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 15 Features:\n")
print(feature_importance.head(15))

# =========================================================
# 6. EXPORT DER ERGEBNISSE
# =========================================================

report_filename = "../../outputs/report_random_forest.txt"

with open(report_filename, "w") as f:
    f.write("=========================================\n")
    f.write("MODELL: Random Forest Classifier (Kaufentscheidung)\n")
    f.write("=========================================\n\n")

    f.write(f"Bester gefundener Threshold: {round(best_thresh, 2)}\n")
    f.write(f"Finaler AUC Score: {round(roc_auc_score(y_test, y_test_pred_proba), 4)}\n\n")

    f.write("CONFUSION MATRIX:\n")
    f.write(np.array2string(confusion_matrix(y_test, y_pred_optimal)) + "\n\n")

    f.write("KLASSIFIKATIONSBERICHT:\n")
    f.write(classification_report(y_test, y_pred_optimal) + "\n\n")

    f.write("TOP 15 FEATURES:\n")
    f.write(feature_importance.head(15).to_string(index=False) + "\n")

print(f"\nDie Ergebnisse wurden erfolgreich in {report_filename} gespeichert!")