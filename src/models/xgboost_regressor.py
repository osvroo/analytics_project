import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from sklearn.metrics import mean_squared_error, mean_absolute_error, log_loss, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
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
# 2. ZIELE FÜR ZWEI STUFEN DEFINIEREN UND SPLITTEN
# =========================================================

y_train_class = (y_train > 1).astype(int)
y_val_class = (y_val > 1).astype(int)
y_test_class = (y_test > 1).astype(int)

# Gewicht für die Minderheitsklasse
pos_weight = (len(y_train_class) - sum(y_train_class)) / sum(y_train_class)

# Validierungsset strikt in Optuna Set und Evaluation Set aufteilen
X_val_opt, X_val_eval, y_val_opt, y_val_eval = train_test_split(
    X_val, y_val, test_size=0.5, random_state=42, stratify=y_val_class
)

y_val_class_opt = (y_val_opt > 1).astype(int)
y_val_class_eval = (y_val_eval > 1).astype(int)

# Regressionsdaten aus den jeweiligen Splits extrahieren
mask_train_reg = y_train > 1
X_train_reg = X_train[mask_train_reg]
y_train_reg = y_train[mask_train_reg]

mask_val_opt_reg = y_val_opt > 1
X_val_reg_opt = X_val_opt[mask_val_opt_reg]
y_val_reg_opt = y_val_opt[mask_val_opt_reg]

mask_val_eval_reg = y_val_eval > 1
X_val_reg_eval = X_val_eval[mask_val_eval_reg]
y_val_reg_eval = y_val_eval[mask_val_eval_reg]

# =========================================================
# 3. OPTUNA ZIELFUNKTIONEN (MIT EARLY STOPPING)
# =========================================================

def objective_clf(trial):
    params = {
        "random_state": 42,
        "tree_method": 'hist',
        "enable_categorical": True,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "scale_pos_weight": pos_weight,
        "early_stopping_rounds": 50,
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "n_jobs": -1
    }

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train_class, eval_set=[(X_val_opt, y_val_class_opt)], verbose=False)

    preds = model.predict_proba(X_val_opt)[:, 1]
    return log_loss(y_val_class_opt, preds)


def objective_reg(trial):
    params = {
        "random_state": 42,
        "tree_method": 'hist',
        "grow_policy": 'lossguide',
        "enable_categorical": True,
        "eval_metric": "mae",
        "objective": "count:poisson",
        "early_stopping_rounds": 50,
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
    model.fit(X_train_reg, y_train_reg, eval_set=[(X_val_reg_opt, y_val_reg_opt)], verbose=False)

    preds = model.predict(X_val_reg_opt)
    return mean_absolute_error(y_val_reg_opt, preds)

# =========================================================
# 4. OPTIMIERUNG UND TRAINING (BEIDE MODELLE)
# =========================================================

print("\nStarte Optuna für Stufe 1 (Klassifikator)...")
study_clf = optuna.create_study(direction="minimize")
study_clf.optimize(objective_clf, n_trials=100)

best_params_clf = study_clf.best_params
best_params_clf.update({
    "random_state": 42,
    "tree_method": 'hist',
    "enable_categorical": True,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "scale_pos_weight": pos_weight,
    "early_stopping_rounds": 50,
    "n_jobs": -1
})

X_train_full = pd.concat([X_train, X_val_opt], ignore_index=True)
y_train_class_full = pd.concat([y_train_class, y_val_class_opt], ignore_index=True)

print("\nTrainiere finales Modell Stufe 1...")
clf_model = xgb.XGBClassifier(**best_params_clf)
clf_model.fit(X_train_full, y_train_class_full, eval_set=[(X_val_eval, y_val_class_eval)], verbose=False)

print("\nStarte Optuna für Stufe 2 (Regressor)...")
study_reg = optuna.create_study(direction="minimize")
study_reg.optimize(objective_reg, n_trials=100)

best_params_reg = study_reg.best_params
best_params_reg.update({
    "random_state": 42,
    "tree_method": 'hist',
    "grow_policy": 'lossguide',
    "enable_categorical": True,
    "eval_metric": "mae",
    "objective": "count:poisson",
    "early_stopping_rounds": 50,
    "n_jobs": -1
})

X_train_reg_full = pd.concat([X_train_reg, X_val_reg_opt], ignore_index=True)
y_train_reg_full = pd.concat([y_train_reg, y_val_reg_opt], ignore_index=True)

print("\nTrainiere finales Modell Stufe 2...")
reg_model = xgb.XGBRegressor(**best_params_reg)
reg_model.fit(X_train_reg_full, y_train_reg_full, eval_set=[(X_val_reg_eval, y_val_reg_eval)], verbose=False)

# =========================================================
# 5. BUSINESS THRESHOLD OPTIMIERUNG AUF F1
# =========================================================
print("\nOptimiere Threshold auf ungesehenen Validierungsdaten (Ziel: F1 Score)...")

val_probs = clf_model.predict_proba(X_val_eval)[:, 1]

best_threshold = 0.5
best_f1 = 0

for th in np.arange(0.1, 0.9, 0.02):
    val_class_preds = (val_probs > th).astype(int)
    f1 = f1_score(y_val_class_eval, val_class_preds)

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = th

print(f"Bester Threshold gefunden: {best_threshold:.2f} (F1 Score: {best_f1:.4f})")

# =========================================================
# 6. FINALE EVALUATION AUF TESTDATEN
# =========================================================

print("\nFühre finale Evaluation auf den Testdaten aus...")

test_probs = clf_model.predict_proba(X_test)[:, 1]
pred_class = (test_probs > best_threshold).astype(int)

# Regressor hocheffizient nur bei Bedarf aufrufen
pred_reg_raw = np.ones(len(X_test))
mask_pred_gt1 = (pred_class == 1)

if mask_pred_gt1.sum() > 0:
    pred_reg_raw[mask_pred_gt1] = reg_model.predict(X_test[mask_pred_gt1])

print("\n=== EVALUATION STUFE 1 (Klassifikator) ===")
print(f"Gewählter Threshold: {best_threshold:.2f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test_class, pred_class))
print("\nClassification Report:")
print(classification_report(y_test_class, pred_class))

# Kombination MIT Rundung (Finale Business Logik)
y_test_pred_rounded_combined = np.where(
    pred_class == 0,
    1,
    np.maximum(2, np.round(pred_reg_raw))
)

# === BERECHNUNG DER METRIKEN ===
mask_1 = y_test == 1
mask_gt1 = y_test > 1

rmse_all = np.sqrt(mean_squared_error(y_test, y_test_pred_rounded_combined))
mae_all = mean_absolute_error(y_test, y_test_pred_rounded_combined)

rmse_rounded_1 = np.sqrt(mean_squared_error(y_test[mask_1], y_test_pred_rounded_combined[mask_1]))
mae_rounded_1 = mean_absolute_error(y_test[mask_1], y_test_pred_rounded_combined[mask_1])

rmse_raw_gt1 = np.sqrt(mean_squared_error(y_test[mask_gt1], pred_reg_raw[mask_gt1]))
mae_raw_gt1 = mean_absolute_error(y_test[mask_gt1], pred_reg_raw[mask_gt1])

rmse_rounded_gt1 = np.sqrt(mean_squared_error(y_test[mask_gt1], y_test_pred_rounded_combined[mask_gt1]))
mae_rounded_gt1 = mean_absolute_error(y_test[mask_gt1], y_test_pred_rounded_combined[mask_gt1])

print("\n=== GESAMTERGEBNIS (Business Logik) ===")
print(f"Gesamt RMSE: {round(rmse_all, 4)}")
print(f"Gesamt MAE:  {round(mae_all, 4)}")

print("\n=== SEGMENT: MENGE IST 1 ===")
print("MIT RUNDUNG (Finale Vorhersage):")
print(f"RMSE: {round(rmse_rounded_1, 4)} | MAE: {round(mae_rounded_1, 4)}")

print("\n=== SEGMENT: MENGE GRÖSSER 1 ===")
print("OHNE RUNDUNG:")
print(f"RMSE: {round(rmse_raw_gt1, 4)} | MAE: {round(mae_raw_gt1, 4)}")
print("MIT RUNDUNG:")
print(f"RMSE: {round(rmse_rounded_gt1, 4)} | MAE: {round(mae_rounded_gt1, 4)}")

# =========================================================
# 7. FEATURE IMPORTANCE UND EXPORT
# =========================================================

print("\n=== FEATURE IMPORTANCE STUFE 1 (Klassifikator) ===")
importance_clf = pd.DataFrame({
    "feature": X_train_full.columns,
    "importance": clf_model.feature_importances_
}).sort_values(by="importance", ascending=False)
print(importance_clf.head(15))

print("\n=== FEATURE IMPORTANCE STUFE 2 (Regressor) ===")
importance_reg = pd.DataFrame({
    "feature": X_train_reg_full.columns,
    "importance": reg_model.feature_importances_
}).sort_values(by="importance", ascending=False)
print(importance_reg.head(15))

report_filename = "../../outputs/report_xgboost_twostage.txt"

with open(report_filename, "w") as f:
    f.write("=========================================\n")
    f.write("MODELL Zwei Stufen XGBoost Voll Optimiert\n")
    f.write("=========================================\n\n")

    f.write("=== EVALUATION STUFE 1 Klassifikator ===\n")
    f.write(f"Gewählter Threshold: {best_threshold:.2f}\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(confusion_matrix(y_test_class, pred_class)) + "\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test_class, pred_class) + "\n\n")

    f.write("=== GESAMTERGEBNIS Business Logik und Gerundet ===\n")
    f.write(f"Gesamt RMSE: {round(rmse_all, 4)}\n")
    f.write(f"Gesamt MAE:  {round(mae_all, 4)}\n\n")

    f.write("=== SEGMENT MENGE IST 1 ===\n")
    f.write("MIT RUNDUNG Finale Vorhersage:\n")
    f.write(f"RMSE: {round(rmse_rounded_1, 4)}\n")
    f.write(f"MAE:  {round(mae_rounded_1, 4)}\n\n")

    f.write("=== SEGMENT MENGE GRÖSSER 1 Grossbesteller ===\n")
    f.write("OHNE RUNDUNG:\n")
    f.write(f"RMSE: {round(rmse_raw_gt1, 4)}\n")
    f.write(f"MAE:  {round(mae_raw_gt1, 4)}\n\n")
    f.write("MIT RUNDUNG:\n")
    f.write(f"RMSE: {round(rmse_rounded_gt1, 4)}\n")
    f.write(f"MAE:  {round(mae_rounded_gt1, 4)}\n\n")

    f.write("=== FEATURE IMPORTANCE STUFE 1 Klassifikator ===\n")
    f.write(importance_clf.head(15).to_string(index=False) + "\n\n")

    f.write("=== FEATURE IMPORTANCE STUFE 2 Regressor ===\n")
    f.write(importance_reg.head(15).to_string(index=False) + "\n\n")

print(f"\nDie Ergebnisse wurden erfolgreich in {report_filename} gespeichert!")