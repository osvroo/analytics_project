# ============================================================
# Feature Selection mit der Filter-Methode
# Zielvariable: order
# Datensatz: sample_df_copy
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif

# ------------------------------------------------------------
# 1. Daten laden
# ------------------------------------------------------------
# Falls sample_df_copy als CSV vorliegt:
df = pd.read_csv("../../data/sample_df_copy.csv")

# Falls sample_df_copy schon als DataFrame existiert, dann stattdessen:
# df = sample_df_copy.copy()

# ------------------------------------------------------------
# 2. Zielvariable definieren
# ------------------------------------------------------------
target = "order"

# Sicherheitscheck
if target not in df.columns:
    raise ValueError(f"Die Zielvariable '{target}' wurde im DataFrame nicht gefunden.")

# ------------------------------------------------------------
# 3. X und y trennen
# ------------------------------------------------------------
X = df.drop(columns=[target])
y = df[target]

# Optional: weitere Zielvariablen oder leakage-gefährdete Variablen entfernen
# Beispiel:
# leakage_columns = ["revenue", "basket", "click"]
# existing_leakage_cols = [col for col in leakage_columns if col in X.columns]
# X = X.drop(columns=existing_leakage_cols)

# ------------------------------------------------------------
# 4. Numerische und kategoriale Variablen identifizieren
# ------------------------------------------------------------
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

print("Anzahl numerische Features:", len(numeric_features))
print("Anzahl kategoriale Features:", len(categorical_features))

# ------------------------------------------------------------
# 5. Train-Test-Split
# Wichtig: Feature Selection nur auf Trainingsdaten fitten
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------------------------------
# 6. Preprocessing definieren
# - numerische Variablen: Median-Imputation
# - kategoriale Variablen: häufigste Kategorie + OneHotEncoding
# ------------------------------------------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ------------------------------------------------------------
# 7. Preprocessing auf Trainingsdaten anwenden
# ------------------------------------------------------------
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ------------------------------------------------------------
# 8. Feature-Namen nach dem Preprocessing holen
# ------------------------------------------------------------
feature_names = preprocessor.get_feature_names_out()

# ------------------------------------------------------------
# 9. Filter-Methode anwenden
# k = Anzahl Features, die behalten werden sollen
# ------------------------------------------------------------
k = 20

selector = SelectKBest(score_func=f_classif, k=k)
X_train_selected = selector.fit_transform(X_train_processed, y_train)
X_test_selected = selector.transform(X_test_processed)

# ------------------------------------------------------------
# 10. Ergebnisse ausgeben
# ------------------------------------------------------------
selected_mask = selector.get_support()
selected_feature_names = feature_names[selected_mask]
selected_scores = selector.scores_[selected_mask]

results_df = pd.DataFrame({
    "feature": selected_feature_names,
    "score": selected_scores
}).sort_values(by="score", ascending=False)

print("\nTop Features aus der Filter-Methode:")
print(results_df)

print("\nShape vor Feature Selection:", X_train_processed.shape)
print("Shape nach Feature Selection:", X_train_selected.shape)