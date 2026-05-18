import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import optuna
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, f1_score
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 1. DATEN LADEN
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

# =========================================================
# 2. DATENVORBEREITUNG FUER LINEARE MODELLE
# =========================================================

print("Bereite Daten fuer Logistische Regression vor (Imputation, OHE, Scaling)...")

numeric_features = [col for col in X_train.columns if col not in categorical_features]

X_train[numeric_features] = X_train[numeric_features].fillna(0)
X_val[numeric_features] = X_val[numeric_features].fillna(0)
X_test[numeric_features] = X_test[numeric_features].fillna(0)

X_train[categorical_features] = X_train[categorical_features].fillna('UNKNOWN')
X_val[categorical_features] = X_val[categorical_features].fillna('UNKNOWN')
X_test[categorical_features] = X_test[categorical_features].fillna('UNKNOWN')

X_train = pd.get_dummies(X_train, columns=categorical_features, drop_first=True)
X_val = pd.get_dummies(X_val, columns=categorical_features, drop_first=True)
X_test = pd.get_dummies(X_test, columns=categorical_features, drop_first=True)

X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# 3. OPTUNA ZIELFUNKTION (LOGISTISCHE REGRESSION)
# =========================================================

def objective(trial):
    params = {
        "random_state": 42,
        "class_weight": "balanced",
        "max_iter": 1000,
        "C": trial.suggest_float("C", 1e-4, 10.0, log=True),
        "solver": "lbfgs"
    }

    model = LogisticRegression(**params)
    model.fit(X_train_scaled, y_train)

    preds = model.predict_proba(X_val_scaled)[:, 1]
    return roc_auc_score(y_val, preds)

# =========================================================
# 4. OPTIMIERUNG UND TRAINING
# =========================================================

print("Starte Hyperparameter Optimierung mit Optuna...")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=10)

print("\nBeste gefundene Parameter:", study.best_params)

print("\nTrainiere finales Modell...")
best_params = study.best_params
best_params.update({
    "random_state": 42,
    "class_weight": "balanced",
    "max_iter": 2000

})

final_model = LogisticRegression(**best_params)
final_model.fit(X_train_scaled, y_train)

# =========================================================
# 5. THRESHOLD OPTIMIERUNG
# =========================================================

print("\nOptimiere Schwellenwert auf Validierungsdaten...")
y_val_pred_proba = final_model.predict_proba(X_val_scaled)[:, 1]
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
# 6. FINALE EVALUATION
# =========================================================

print("\nFuehre finale Evaluation auf den Testdaten aus...")
y_test_pred_proba = final_model.predict_proba(X_test_scaled)[:, 1]
y_pred_optimal = (y_test_pred_proba > best_thresh).astype(int)

print(f"Finaler AUC Score auf Testdaten: {round(roc_auc_score(y_test, y_test_pred_proba), 4)}")
print("\nConfusion Matrix auf Testdaten:")
print(confusion_matrix(y_test, y_pred_optimal))
print("\nKlassifikationsbericht auf Testdaten:")
print(classification_report(y_test, y_pred_optimal))

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": np.abs(final_model.coef_[0])
}).sort_values(by="importance", ascending=False)

print("\nTop 15 Features:")
print(feature_importance.head(15))

# =========================================================
# 7. EXPORT DER ERGEBNISSE
# =========================================================

report_filename = "../../outputs/report_logistic_regression.txt"

with open(report_filename, "w") as f:
    f.write("=========================================\n")
    f.write("MODELL: Logistic Regression (Kaufentscheidung)\n")
    f.write("=========================================\n\n")

    f.write(f"Bester gefundener Threshold: {round(best_thresh, 2)}\n")
    f.write(f"Finaler AUC Score: {round(roc_auc_score(y_test, y_test_pred_proba), 4)}\n\n")

    f.write("CONFUSION MATRIX:\n")
    f.write(np.array2string(confusion_matrix(y_test, y_pred_optimal)) + "\n\n")

    f.write("KLASSIFIKATIONSBERICHT:\n")
    f.write(classification_report(y_test, y_pred_optimal) + "\n\n")

    f.write("TOP 15 FEATURES (Absolute Koeffizienten):\n")
    f.write(feature_importance.head(15).to_string(index=False) + "\n")

print(f"\nDie Ergebnisse wurden erfolgreich in {report_filename} gespeichert!")