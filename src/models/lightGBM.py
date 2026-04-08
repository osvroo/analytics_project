import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. Daten laden
# Achte darauf, den Pfad wieder anzupassen, falls die Dateien woanders liegen
train_df = pd.read_csv('../../data/train_encoded.csv')
test_df = pd.read_csv('../../data/test_encoded.csv')

# 2. X und y trennen
target = 'order'
X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_test = test_df.drop(columns=[target])
y_test = test_df[target]

# 3. LightGBM Modell initialisieren
model = lgb.LGBMClassifier(
    random_state=42,
    class_weight='balanced',
    n_estimators=100
)

# 4. Modell trainieren
print("Starte Training...")
model.fit(X_train, y_train)
print("Training abgeschlossen!")

# 5. Vorhersagen auf den Testdaten machen
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 6. Auswertung anzeigen
print("\nKlassifikationsbericht:")
print(classification_report(y_test, y_pred))

auc_score = roc_auc_score(y_test, y_pred_proba)
print("ROC AUC Score:", round(auc_score, 4))