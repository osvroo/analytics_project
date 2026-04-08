import os
import pandas as pd
import sklearn.feature_selection as fs
from sklearn.impute import SimpleImputer

##### Datei laden
df = pd.read_csv("../../data/sample_df_copy_1.csv")

##### X und y definieren
y = df["order"]
X = df.drop(columns=["order"])

print("Shape vor Encoding:", X.shape)

##### One-Hot-Encoding (für alle kategorialen Variablen)
X = pd.get_dummies(X, drop_first=False)

print("Shape nach Encoding:", X.shape)

##### NaNs sinnvoll behandeln
if "competitorPrice" in X.columns:
    X["competitorPrice"] = X["competitorPrice"].fillna(0)

if "price_diff_competitor" in X.columns:
    X["price_diff_competitor"] = X["price_diff_competitor"].fillna(0)

##### Restliche NaNs prüfen
nan_counts = X.isna().sum()
nan_counts = nan_counts[nan_counts > 0]

print("\nSpalten mit NaN (nach Spezialbehandlung):")
print(nan_counts.sort_values(ascending=False))

print("\nTotal NaNs im Datensatz:", X.isna().sum().sum())

##### Falls noch NaNs vorhanden → Median-Imputation
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

######## Filter-Methode

# 1. Initialize
kb = fs.SelectKBest(score_func=fs.f_classif, k=20)

# 2. Fit
kb.fit(X_imputed, y)

# 3. Transform
X_kb = kb.transform(X_imputed)

print("\nShape nach Feature Selection:", X_kb.shape)

##### Ergebnisse ausgeben
selected_features = X.columns[kb.get_support()]
selected_scores = kb.scores_[kb.get_support()]

results_df = pd.DataFrame({
    "feature": selected_features,
    "score": selected_scores
}).sort_values(by="score", ascending=False)

print("\nTop Features aus der Filter-Methode:")
print(results_df)

##### Optional: speichern
output_path = "../../outputs/feature_selection_filter.csv"

os.makedirs(os.path.dirname(output_path), exist_ok=True)
results_df.to_csv(output_path, index=False)

print("\nFeature-Liste gespeichert unter:")
print(output_path)