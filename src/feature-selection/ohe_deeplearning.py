import pandas as pd
import numpy as np

print("Lade bereinigte Basis-Daten für One-Hot-Encoding...")
# Wir gehen davon aus, dass du die Dateien aus dem vorherigen Skript hier lädst
X_train_final = pd.read_csv('data/train_encoded.csv', low_memory=False)
X_val_final = pd.read_csv('data/val_encoded.csv', low_memory=False)
X_test_final = pd.read_csv('data/test_encoded.csv', low_memory=False)

# 1. Definiere alle Spalten, die noch Strings/Kategorien sind
categorical_cols = [
    'pharmForm_grouped', 
    'manufacturer_grouped', 
    'availability_trans', 
    'unit_std', 
    'campaignIndex'
]

# (Optional, falls diese Spalten nicht schon numerisch vorliegen, hier hinzufügen)
# z.B. 'availability', 'salesIndex', 'day_of_week'

print(f"Führe One-Hot-Encoding durch für: {categorical_cols}")

# 2. OHE auf Trainingsdaten anwenden
# drop_first=False ist für Deep Learning und kNN oft sicherer als drop_first=True
X_train_ohe = pd.get_dummies(X_train_final, columns=categorical_cols, drop_first=False)

# Speicheroptimierung: get_dummies erzeugt Booleans, wir wollen saubere int8 oder float32 für DL
for col in X_train_ohe.columns:
    if X_train_ohe[col].dtype == bool:
        X_train_ohe[col] = X_train_ohe[col].astype(np.int8)

# 3. Den "Bauplan" (die exakten Spaltennamen) des Train-Sets speichern
train_columns = X_train_ohe.columns

# 4. OHE auf Val und Test anwenden
X_val_ohe = pd.get_dummies(X_val_final, columns=categorical_cols, drop_first=False)
X_test_ohe = pd.get_dummies(X_test_final, columns=categorical_cols, drop_first=False)

# 5. SYNCHRONISATION (Der wichtigste Schritt für Keras!)
# Fügt fehlende OHE-Spalten (mit 0) hinzu und wirft Spalten weg, die nicht im Train-Set existieren.
X_val_ohe = X_val_ohe.reindex(columns=train_columns, fill_value=0)
X_test_ohe = X_test_ohe.reindex(columns=train_columns, fill_value=0)

# Auch hier Speicheroptimierung
for col in X_val_ohe.columns:
    if X_val_ohe[col].dtype == bool:
        X_val_ohe[col] = X_val_ohe[col].astype(np.int8)
        
for col in X_test_ohe.columns:
    if X_test_ohe[col].dtype == bool:
        X_test_ohe[col] = X_test_ohe[col].astype(np.int8)

print("Encoding erfolgreich!")
print(f"Neue Shape Train: {X_train_ohe.shape}")
print(f"Neue Shape Val:   {X_val_ohe.shape}")
print(f"Neue Shape Test:  {X_test_ohe.shape}")

# 6. Als imputed/DL-ready Dateien exportieren
print("\nExportiere OHE-Dateien...")
X_train_ohe.to_csv('data/train_encoded_ohe.csv', index=False)
X_val_ohe.to_csv('data/val_encoded_ohe.csv', index=False)
X_test_ohe.to_csv('data/test_encoded_ohe.csv', index=False)

print("Fertig für kNN-Imputation und Deep Learning!")