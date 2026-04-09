import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    f1_score
)




# 1. Daten laden (Die bereits encodierten Dateien nutzen)
train_df = pd.read_csv('../../data/train_encoded.csv')
test_df = pd.read_csv('../../data/test_encoded.csv')

# 2. X und y definieren
# Die Zielvariable 'order' zeigt an, ob ein Produkt gekauft wurde [cite: 14, 23]
target = 'order'

X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_test = test_df.drop(columns=[target])
y_test = test_df[target]

# 3. Random Forest Modell initialisieren
# Wir nutzen class_weight="balanced", um das Ungleichgewicht der Klassen zu behandeln
model_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# 4. Training
print("Starte Training mit Random Forest...")
model_rf.fit(X_train, y_train)
print("Training abgeschlossen!")

# 5. Vorhersagen (Predictions)
y_pred = model_rf.predict(X_test)
y_prob = model_rf.predict_proba(X_test)[:, 1]

# 6. Evaluation
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("F1-Score:", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

print("\nKlassifikationsbericht:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Feature Importance
# Zeigt, welche Attribute (z.B. Preisinteraktionen) den Kauf beeinflussen [cite: 9, 33]
feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model_rf.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 20 Features für die Kaufentscheidung:")
print(feature_importance.head(20))