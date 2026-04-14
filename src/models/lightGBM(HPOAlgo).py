import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# 1. Nur die Trainingsdaten laden
train_df = pd.read_csv('../../data/train_encoded.csv')

# Platzhalter wieder in echte fehlende Werte (NaN) umwandeln
train_df = train_df.replace(-999, np.nan)

# 2. X und y trennen
target = 'order'
X = train_df.drop(columns=[target])
y = train_df[target]

# 3. Interner Split für Optuna (wir verstecken 20 Prozent der Trainingsdaten zum Testen der Parameter)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# 4. Optuna Zielfunktion definieren
def objective(trial):
    param = {
        'objective': 'binary',
        'metric': 'auc',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'random_state': 42,
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 5, 25),
        'num_leaves': trial.suggest_int('num_leaves', 31, 200),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
    }

    gbm = lgb.LGBMClassifier(**param)

    # Early Stopping beendet das Training frühzeitig, wenn sich der Score nicht mehr verbessert
    gbm.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )

    preds = gbm.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, preds)
    return auc


# 5. Suche starten
print("Starte Optuna HPO...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30)

# 6. Ergebnisse ausgeben
print(f"\nBester AUC Score: {study.best_value}")
print("Beste Parameter gefunden:")
for key, value in study.best_params.items():
    print(f"    {key}: {value}")