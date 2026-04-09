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
    # class_weight='balanced' haben wir entfernt!
    scale_pos_weight=2.5,  # Sanfterer Fokus auf die Käufe
    n_estimators=300,      # Mehr Bäume bauen
    learning_rate=0.05,    # Langsamer und vorsichtiger lernen
    max_depth=7,           # Maximale Tiefe der Bäume beschränken
    num_leaves=31,         # Anzahl der Endknoten pro Baum
    n_jobs=-1              # Alle Prozessorkerne deines Rechners nutzen
)

# 4. Modell trainieren
print("Starte Training...")
model.fit(X_train, y_train)
print("Training abgeschlossen!")



# 5. Vorhersagen auf den Testdaten machen
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 1. Confusion Matrix ausgeben
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 2. Feature Importance extrahieren
# LightGBM nutzt standardmäßig 'split' (wie oft ein Feature genutzt wurde)
feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 20 Features (LightGBM):")
print(feature_importance.head(20))

# 6. Auswertung anzeigen
print("\nKlassifikationsbericht:")
print(classification_report(y_test, y_pred))

auc_score = roc_auc_score(y_test, y_pred_proba)
print("ROC AUC Score:", round(auc_score, 4))