import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from sklearn.metrics import mean_squared_error, mean_absolute_error, log_loss, classification_report, confusion_matrix
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 1. DATEN LADEN UND FILTERN
# =========================================================

print("Lade Daten für das Two Stage Training...")
train_df = pd.read_csv('../../data/train_encoded.csv', low_memory=False)
val_df = pd.read_csv('../../data/val_encoded.csv', low_memory=False)
test_df = pd.read_csv('../../data/test_encoded.csv', low_memory=False)

# Nur erfolgreiche Bestellungen filtern (order == 1)
train_df = train_df[train_df['order'] == 1].copy()
val_df = val_df[val_df['order'] == 1].copy()
test_df = test_df[test_df['order'] == 1].copy()

target = 'quantity'
cols_to_drop = [target, 'order']

y_train = train_df[target]
X_train = train_df.drop(columns=cols_to_drop, errors='ignore')

y_val = val_df[target]
X_val = val_df.drop(columns=cols_to_drop, errors='ignore')

y_test = test_df[target]
X_test = test_df.drop(columns=cols_to_drop, errors='ignore')

categorical_features = [
    "availability", "salesIndex", "campaignIndex",
    "unit_std", "day_of_week", "pharmForm_grouped",
    "manufacturer_grouped", "availability_trans"
]

# Kategorien synchronisieren
for col in categorical_features:
    X_train[col] = X_train[col].astype("category")
    X_val[col] = pd.Categorical(X_val[col], categories=X_train[col].cat.categories)
    X_test[col] = pd.Categorical(X_test[col], categories=X_train[col].cat.categories)

# =========================================================
# 2. ZIELE FÜR ZWEI STUFEN DEFINIEREN
# =========================================================

# Stufe 1 (Klassifikation): Ist die Menge grösser als 1? (0 = Nein, 1 = Ja)
y_train_class = (y_train > 1).astype(int)
y_val_class = (y_val > 1).astype(int)
y_test_class = (y_test > 1).astype(int)

# Stufe 2 (Regression): Nur Zeilen behalten, wo die Menge grösser als 1 ist
mask_train_reg = y_train > 1
X_train_reg = X_train[mask_train_reg]
y_train_reg = y_train[mask_train_reg]

mask_val_reg = y_val > 1
X_val_reg = X_val[mask_val_reg]
y_val_reg = y_val[mask_val_reg]


# =========================================================
# 3. OPTUNA ZIELFUNKTIONEN
# =========================================================

def objective_clf(trial):
    params = {
        "random_state": 42,
        "tree_method": 'hist',
        "enable_categorical": True,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "n_jobs": -1
    }

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train_class, verbose=False)

    # Logloss auf den Validierungsdaten minimieren
    preds = model.predict_proba(X_val)[:, 1]
    return log_loss(y_val_class, preds)


def objective_reg(trial):
    params = {
        "random_state": 42,
        "tree_method": 'hist',
        "grow_policy": 'lossguide',
        "enable_categorical": True,
        "eval_metric": "mae",
        "objective": "count:poisson",
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "max_leaves": trial.suggest_int("max_leaves", 31, 127),
        "min_child_weight": trial.suggest_int("min_child_weight", 10, 50),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "n_jobs": -1
    }

    model = xgb.XGBRegressor(**params)

    # NUR auf den Grossbestellern trainieren
    model.fit(X_train_reg, y_train_reg, verbose=False)

    preds = model.predict(X_val_reg)
    mae = mean_absolute_error(y_val_reg, preds)
    return mae


# =========================================================
# 4. OPTIMIERUNG UND TRAINING DER BEIDEN MODELLE
# =========================================================

print("\nStarte Optuna für Stufe 1 (Klassifikator)...")
study_clf = optuna.create_study(direction="minimize")
# Weniger Trials für den Klassifikator, da der Parameterraum kleiner ist
study_clf.optimize(objective_clf, n_trials=30)

print("\nTrainiere finales Modell Stufe 1...")
best_params_clf = study_clf.best_params
best_params_clf.update({
    "random_state": 42,
    "tree_method": 'hist',
    "enable_categorical": True,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_jobs": -1
})
clf_model = xgb.XGBClassifier(**best_params_clf)
clf_model.fit(X_train, y_train_class, verbose=False)

print("\nStarte Optuna für Stufe 2 (Regressor)...")
study_reg = optuna.create_study(direction="minimize")
study_reg.optimize(objective_reg, n_trials=30)

print("\nTrainiere finales Modell Stufe 2...")
best_params_reg = study_reg.best_params
best_params_reg.update({
    "random_state": 42,
    "tree_method": 'hist',
    "grow_policy": 'lossguide',
    "enable_categorical": True,
    "eval_metric": "mae",
    "objective": "count:poisson",
    "n_jobs": -1
})
reg_model = xgb.XGBRegressor(**best_params_reg)
reg_model.fit(X_train_reg, y_train_reg, verbose=False)

# =========================================================
# 5. FINALE EVALUATION (TWO STAGE)
# =========================================================

print("\nFühre finale Evaluation auf den Testdaten aus...")

# 1. Beide Modelle erzeugen Vorhersagen auf dem kompletten Testset
pred_class = clf_model.predict(X_test)
pred_reg_raw = reg_model.predict(X_test)

print("\n=== EVALUATION STUFE 1 (Klassifikator) ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test_class, pred_class))
print("\nClassification Report:")
print(classification_report(y_test_class, pred_class))

# 2. Kombination OHNE Rundung (Rohe Modellvorhersagen)
y_test_pred_raw_combined = np.where(pred_class == 0, 1.0, pred_reg_raw)

# 3. Kombination MIT Rundung (Finale Business Logik)
y_test_pred_rounded_combined = np.where(
    pred_class == 0,
    1,
    np.maximum(2, np.round(pred_reg_raw))
)

# === BERECHNUNG DER METRIKEN ===

# Filter für die echten Gruppen erstellen
mask_1 = y_test == 1
mask_gt1 = y_test > 1

# Gesamtwerte (Mit Rundung)
rmse_all = np.sqrt(mean_squared_error(y_test, y_test_pred_rounded_combined))
mae_all = mean_absolute_error(y_test, y_test_pred_rounded_combined)

# Werte für Menge = 1 (Ohne Rundung)
rmse_raw_1 = np.sqrt(mean_squared_error(y_test[mask_1], y_test_pred_raw_combined[mask_1]))
mae_raw_1 = mean_absolute_error(y_test[mask_1], y_test_pred_raw_combined[mask_1])

# Werte für Menge = 1 (Mit Rundung)
rmse_rounded_1 = np.sqrt(mean_squared_error(y_test[mask_1], y_test_pred_rounded_combined[mask_1]))
mae_rounded_1 = mean_absolute_error(y_test[mask_1], y_test_pred_rounded_combined[mask_1])

# Werte für Menge > 1 (Ohne Rundung)
rmse_raw_gt1 = np.sqrt(mean_squared_error(y_test[mask_gt1], y_test_pred_raw_combined[mask_gt1]))
mae_raw_gt1 = mean_absolute_error(y_test[mask_gt1], y_test_pred_raw_combined[mask_gt1])

# Werte für Menge > 1 (Mit Rundung)
rmse_rounded_gt1 = np.sqrt(mean_squared_error(y_test[mask_gt1], y_test_pred_rounded_combined[mask_gt1]))
mae_rounded_gt1 = mean_absolute_error(y_test[mask_gt1], y_test_pred_rounded_combined[mask_gt1])

print("\n=== GESAMTERGEBNIS (Business Logik) ===")
print(f"Gesamt RMSE: {round(rmse_all, 4)}")
print(f"Gesamt MAE:  {round(mae_all, 4)}")

print("\n=== SEGMENT: MENGE = 1 ===")
print("OHNE RUNDUNG:")
print(f"RMSE: {round(rmse_raw_1, 4)} | MAE: {round(mae_raw_1, 4)}")
print("MIT RUNDUNG:")
print(f"RMSE: {round(rmse_rounded_1, 4)} | MAE: {round(mae_rounded_1, 4)}")

print("\n=== SEGMENT: MENGE > 1 ===")
print("OHNE RUNDUNG:")
print(f"RMSE: {round(rmse_raw_gt1, 4)} | MAE: {round(mae_raw_gt1, 4)}")
print("MIT RUNDUNG:")
print(f"RMSE: {round(rmse_rounded_gt1, 4)} | MAE: {round(mae_rounded_gt1, 4)}")

# =========================================================
# 6. FEATURE IMPORTANCE & EXPORT DER ERGEBNISSE
# =========================================================

# Zuerst berechnen und in der Konsole anzeigen
print("\n=== FEATURE IMPORTANCE STUFE 1 (Klassifikator) ===")
importance_clf = pd.DataFrame({
    "feature": X_train.columns,
    "importance": clf_model.feature_importances_
}).sort_values(by="importance", ascending=False)
print(importance_clf.head(15))

print("\n=== FEATURE IMPORTANCE STUFE 2 (Regressor) ===")
importance_reg = pd.DataFrame({
    "feature": X_train.columns,
    "importance": reg_model.feature_importances_
}).sort_values(by="importance", ascending=False)
print(importance_reg.head(15))


# Dann alles sauber in die Datei schreiben
report_filename = "../../outputs/report_xgboost_twostage.txt"

with open(report_filename, "w") as f:
    f.write("=========================================\n")
    f.write("MODELL: Two Stage XGBoost (Klassifikator + Poisson Regressor)\n")
    f.write("=========================================\n\n")

    f.write("=== EVALUATION STUFE 1 (Klassifikator) ===\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(confusion_matrix(y_test_class, pred_class)) + "\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test_class, pred_class) + "\n\n")

    f.write("=== GESAMTERGEBNIS (Business Logik / Gerundet) ===\n")
    f.write(f"Gesamt RMSE: {round(rmse_all, 4)}\n")
    f.write(f"Gesamt MAE:  {round(mae_all, 4)}\n\n")

    f.write("=== SEGMENT: MENGE > 1 (Grossbesteller) ===\n")
    f.write("OHNE RUNDUNG:\n")
    f.write(f"RMSE: {round(rmse_raw_gt1, 4)}\n")
    f.write(f"MAE:  {round(mae_raw_gt1, 4)}\n\n")
    f.write("MIT RUNDUNG:\n")
    f.write(f"RMSE: {round(rmse_rounded_gt1, 4)}\n")
    f.write(f"MAE:  {round(mae_rounded_gt1, 4)}\n\n")

    f.write("=== FEATURE IMPORTANCE STUFE 1 (Klassifikator) ===\n")
    f.write(importance_clf.head(15).to_string(index=False) + "\n\n")

    f.write("=== FEATURE IMPORTANCE STUFE 2 (Regressor) ===\n")
    f.write(importance_reg.head(15).to_string(index=False) + "\n\n")

print(f"\nDie Ergebnisse wurden erfolgreich in {report_filename} gespeichert!")