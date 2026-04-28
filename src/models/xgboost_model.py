import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, f1_score
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 1. DATEN LADEN
# =========================================================

print("Lade Daten für das Training...")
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

# FIX 1: Kategorien synchronisieren
# Wir nutzen das Kategoriensystem von X_train für alle anderen Sets.
for col in categorical_features:
    X_train[col] = X_train[col].astype("category")
    X_val[col] = pd.Categorical(X_val[col], categories=X_train[col].cat.categories)
    X_test[col] = pd.Categorical(X_test[col], categories=X_train[col].cat.categories)

ratio = float(y_train.value_counts()[0]) / y_train.value_counts()[1]

# =========================================================
# 2. OPTUNA ZIELFUNKTION
# =========================================================

def objective(trial):
    # Erlaube eine leichte Variation der Ratio für die optimale Precision/Recall Balance
    scale_weight_tuned = trial.suggest_float("scale_pos_weight", ratio * 0.85, ratio * 1.15)

    params = {
        "random_state": 42,
        "tree_method": 'hist',
        "grow_policy": 'lossguide',
        "enable_categorical": True,
        "scale_pos_weight": scale_weight_tuned,
        "eval_metric": "auc",
        "n_estimators": 2000,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "max_leaves": trial.suggest_int("max_leaves", 31, 127),
        "min_child_weight": trial.suggest_int("min_child_weight", 10, 50),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 1.0, log=True),
        "early_stopping_rounds": 50, # Korrekt integriert bei XGBoost
        "n_jobs": -1
    }

    model = xgb.XGBClassifier(**params)

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    preds = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, preds)

# =========================================================
# 3. OPTIMIERUNG UND TRAINING
# =========================================================

print("Starte Hyperparameter Optimierung mit Optuna...")
study = optuna.create_study(direction="maximize")
# n_trials anpassen, je nachdem wie viel Zeit ihr für die Optimierung habt
study.optimize(objective, n_trials=5)

print("\nBeste gefundene Parameter:", study.best_params)

print("\nTrainiere finales Modell...")
best_params = study.best_params
best_params.update({
    "random_state": 42,
    "tree_method": 'hist',
    "grow_policy": 'lossguide',
    "enable_categorical": True,
    "scale_pos_weight": ratio,
    "eval_metric": "auc",
    "n_jobs": -1,
    "early_stopping_rounds": 100
})

final_model = xgb.XGBClassifier(**best_params)

final_model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
)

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

print("\nFühre finale Evaluation auf den Testdaten aus...")
y_test_pred_proba = final_model.predict_proba(X_test)[:, 1]
y_pred_optimal = (y_test_pred_proba > best_thresh).astype(int)

print(f"Finaler AUC Score auf Testdaten: {round(roc_auc_score(y_test, y_test_pred_proba), 4)}")
print("\nConfusion Matrix auf Testdaten:")
print(confusion_matrix(y_test, y_pred_optimal))
print("\nKlassifikationsbericht auf Testdaten:")
print(classification_report(y_test, y_pred_optimal))

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": final_model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 15 Features:")
print(feature_importance.head(15))

# =========================================================
# 6. EXPORT DER ERGEBNISSE (KLASSIFIKATION)
# =========================================================

# Passe den Namen fuer jedes Modell an, z.B. "report_xgboost_class.txt"
report_filename = "../../outputs/report_xgboost.txt"

with open(report_filename, "w") as f:
    f.write("=========================================\n")
    f.write("MODELL: XGBoost Classifier (Kaufentscheidung)\n")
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