import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# 1. Daten laden
train_df = pd.read_csv('../../data/train_encoded.csv')
test_df = pd.read_csv('../../data/test_encoded.csv')

# 2. X und y definieren
target = 'order'

X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_test = test_df.drop(columns=[target])
y_test = test_df[target]

# 3. Random Forest Modell initialisieren mit den besten Optuna Parametern
model_rf = RandomForestClassifier(
    n_estimators=141,
    max_depth=25,
    min_samples_split=24,
    min_samples_leaf=20,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

# 4. Training
print("Starte Training mit optimiertem Random Forest...")
model_rf.fit(X_train, y_train)
print("Training abgeschlossen!")

# 5. Vorhersagen
y_pred = model_rf.predict(X_test)
y_prob = model_rf.predict_proba(X_test)[:, 1]

# 6. Evaluation
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("ROC AUC:", round(roc_auc_score(y_test, y_prob), 4))

print("\nKlassifikationsbericht:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Feature Importance extrahieren
feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model_rf.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 20 Features für die Kaufentscheidung:")
print(feature_importance.head(20))