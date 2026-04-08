import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score

# Daten laden
df = pd.read_csv("../../data/sample_df_copy_1.csv")

# Top-Features aus Filter-Methode laden
feature_df = pd.read_csv("../../outputs/feature_selection_filter.csv")
selected_features = feature_df["feature"].tolist()

# X und y definieren
y = df["order"]
X = df.drop(columns=["order"])

# One-Hot-Encoding
X = pd.get_dummies(X, drop_first=False)

# NaNs sinnvoll behandeln
if "competitorPrice" in X.columns:
    X["competitorPrice"] = X["competitorPrice"].fillna(0)

if "price_diff_competitor" in X.columns:
    X["price_diff_competitor"] = X["price_diff_competitor"].fillna(0)

# Restliche NaNs imputieren
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Nur ausgewählte Features verwenden
selected_features = [col for col in selected_features if col in X_imputed.columns]
X_selected = X_imputed[selected_features]

# Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Modell trainieren
model_log = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model_log.fit(X_train, y_train)

# Vorhersagen
y_pred = model_log.predict(X_test)
y_prob = model_log.predict_proba(X_test)[:, 1]

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))