import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score, confusion_matrix

# 1. Daten laden
train_df = pd.read_csv('../../data/train_encoded.csv')
test_df = pd.read_csv('../../data/test_encoded.csv')

# 2. X und y definieren
target = 'order'
X_train = train_df.drop(columns=[target])
y_train = train_df[target]
X_test = test_df.drop(columns=[target])
y_test = test_df[target]

# 3. Fehlende Werte (NaN) behandeln (WICHTIG für Logistische Regression)
# Wir füllen NaNs mit dem Median der jeweiligen Spalte
imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# 4. Skalierung
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# 5. Modell initialisieren
# n_jobs wurde entfernt, da es in neueren Versionen für LogisticRegression ignoriert wird
model_log = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)




# 6. Training
print("Starte Training der Logistischen Regression (mit Imputing)...")
model_log.fit(X_train_scaled, y_train)
print("Training abgeschlossen!")

# 7. Vorhersagen
y_pred = model_log.predict(X_test_scaled)
y_prob = model_log.predict_proba(X_test_scaled)[:, 1]

# 8. Evaluation
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

print("\nKlassifikationsbericht:")
print(classification_report(y_test, y_pred))

# Koeffizienten-Analyse
importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "coefficient": model_log.coef_[0]
}).sort_values(by="coefficient", ascending=False)

print("\nTop positive Einflüsse:")
print(importance_df.head(10))