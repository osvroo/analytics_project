import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# 1. DATEN LADEN UND FILTERN
# =========================================================

print("Lade Daten für das Regressionstraining...")
train_df = pd.read_csv('../../data/train_encoded.csv', low_memory=False)
val_df = pd.read_csv('../../data/val_encoded.csv', low_memory=False)
test_df = pd.read_csv('../../data/test_encoded.csv', low_memory=False)

# Nur erfolgreiche Bestellungen filtern (order == 1)
train_df = train_df[train_df['order'] == 1].copy()
val_df = val_df[val_df['order'] == 1].copy()
test_df = test_df[test_df['order'] == 1].copy()

target = 'quantity'
# Die Spalte 'order' hat nun keine Varianz mehr (immer 1), also können wir sie löschen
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
# 2. OPTUNA ZIELFUNKTION (REGRESSION)
# =========================================================

def objective(trial):
    params = {
        "random_state": 42,
        "tree_method": 'hist',
        "grow_policy": 'lossguide',
        "enable_categorical": True,
        "eval_metric": "mae",
        # HIER ANGEPASST: Poisson Regression für Zähldaten (Count Data)
        "objective": "count:poisson",
        # HIER ANGEPASST: n_estimators wird nun direkt von Optuna optimiert
        "n_estimators": trial.suggest_int("n_estimators", 100, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "max_leaves": trial.suggest_int("max_leaves", 31, 127),
        "min_child_weight": trial.suggest_int("min_child_weight", 10, 50),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 1.0, log=True),
        "n_jobs": -1
    }

    model = xgb.XGBRegressor(**params)

    # HIER ANGEPASST: eval_set und early_stopping entfernt, um Doppelnutzung zu vermeiden
    model.fit(
        X_train,
        y_train,
        verbose=False
    )

    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    return mae

# =========================================================
# 3. OPTIMIERUNG UND TRAINING
# =========================================================

print("Starte Hyperparameter Optimierung mit Optuna (Ziel: MAE minimieren)...")
study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=30)

print("\nBeste gefundene Parameter:", study.best_params)

print("\nTrainiere finales Modell...")
best_params = study.best_params
best_params.update({
    "random_state": 42,
    "tree_method": 'hist',
    "grow_policy": 'lossguide',
    "enable_categorical": True,
    "eval_metric": "mae",
    "objective": "count:poisson",
    "n_jobs": -1
    # n_estimators kommt nun direkt als bester Wert aus study.best_params
})

final_model = xgb.XGBRegressor(**best_params)

final_model.fit(
    X_train,
    y_train,
    verbose=100
)

# =========================================================
# 4. FINALE EVALUATION
# =========================================================

print("\nFühre finale Evaluation auf den Testdaten aus...")
y_test_pred_raw = final_model.predict(X_test)

# 1. Auswertung OHNE Rundung (Rohe Modellvorhersagen)
rmse_test_raw = np.sqrt(mean_squared_error(y_test, y_test_pred_raw))
mae_test_raw = mean_absolute_error(y_test, y_test_pred_raw)

print("\n ERGEBNISSE OHNE RUNDUNG (Rohe mathematische Werte) ")
print(f"RMSE: {round(rmse_test_raw, 4)}")
print(f"MAE:  {round(mae_test_raw, 4)}")

# 2. Auswertung MIT Rundung (Business Case Logik)
# Man kann keine halben Produkte kaufen und die Mindestmenge bei order=1 ist 1.
y_test_pred_rounded = np.maximum(1, np.round(y_test_pred_raw))

rmse_test_rounded = np.sqrt(mean_squared_error(y_test, y_test_pred_rounded))
mae_test_rounded = mean_absolute_error(y_test, y_test_pred_rounded)

print("\n ERGEBNISSE MIT RUNDUNG (Finale Business Logik) ")
print(f"RMSE: {round(rmse_test_rounded, 4)}")
print(f"MAE:  {round(mae_test_rounded, 4)}")

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": final_model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 15 Features für die Vorhersage der Menge:")
print(feature_importance.head(15))

# =========================================================
# 5. EXPORT DER ERGEBNISSE (REGRESSION)
# =========================================================

report_filename = "../../outputs/report_xgboost_regressor.txt"

with open(report_filename, "w") as f:
    f.write("=========================================\n")
    f.write("MODELL: XGBoost Regressor (Bestellmenge, MAE optimiert, Poisson)\n")
    f.write("=========================================\n\n")

    f.write(" ERGEBNISSE OHNE RUNDUNG \n")
    f.write(f"Roher RMSE auf Testdaten: {round(rmse_test_raw, 4)}\n")
    f.write(f"Roher MAE auf Testdaten:  {round(mae_test_raw, 4)}\n\n")

    f.write(" ERGEBNISSE MIT RUNDUNG (Business Case) \n")
    f.write(f"Finaler RMSE auf Testdaten: {round(rmse_test_rounded, 4)}\n")
    f.write(f"Finaler MAE auf Testdaten:  {round(mae_test_rounded, 4)}\n\n")

    f.write("TOP 15 FEATURES:\n")
    f.write(feature_importance.head(15).to_string(index=False) + "\n")

print(f"\nDie Ergebnisse wurden erfolgreich in {report_filename} gespeichert!")