import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. Daten laden
train_df = pd.read_csv('../../data/train_encoded.csv')
test_df = pd.read_csv('../../data/test_encoded.csv')

# Platzhalter wieder in echte fehlende Werte (NaN) umwandeln für LightGBM
train_df = train_df.replace(-999, np.nan)
test_df = test_df.replace(-999, np.nan)

# 2. X und y trennen
target = 'order'
X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_test = test_df.drop(columns=[target])
y_test = test_df[target]

# 3. LightGBM Modell initialisieren mit den NEUEN besten Optuna Parametern
model = lgb.LGBMClassifier(
    random_state=42,
    n_estimators=585,
    learning_rate=0.019538806867561924,
    max_depth=20,
    num_leaves=162,
    min_child_samples=31,
    subsample=0.6014500192940022,
    colsample_bytree=0.6462200914080757,
    n_jobs=-1
)

# 4. Modell trainieren
print("Starte Training mit den neuen Optuna Parametern...")
model.fit(X_train, y_train)
print("Training abgeschlossen!")

# 5. Vorhersagen auf den Testdaten machen
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 6. Auswertung anzeigen
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature Importance extrahieren
feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 20 Features (LightGBM):")
print(feature_importance.head(20))

print("\nKlassifikationsbericht:")
print(classification_report(y_test, y_pred))

auc_score = roc_auc_score(y_test, y_pred_proba)
print("ROC AUC Score:", round(auc_score, 4))