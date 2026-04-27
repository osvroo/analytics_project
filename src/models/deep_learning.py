import os
import pandas as pd
import numpy as np
import optuna
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import AUC
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

# =========================================================
# 1. PFADE & SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

TRAIN_PATH = os.path.join(DATA_DIR, "train_encoded_imputed.csv")
VAL_PATH   = os.path.join(DATA_DIR, "val_encoded_imputed.csv")
TEST_PATH  = os.path.join(DATA_DIR, "test_encoded_imputed.csv")

N_TRIALS = 30 
EPOCHS = 50
BATCH_SIZE = 256
BUSINESS_THRESHOLD = 0.23

def setup_gpu():
    """Prüft und konfiguriert die NVIDIA GPU für TensorFlow."""
    print("=" * 60)
    print("🤖 Prüfe Hardware-Beschleunigung (NVIDIA GPU)...")
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        try:
            # Memory Growth verhindert, dass TF sofort den ganzen VRAM reserviert
            tf.config.experimental.set_memory_growth(physical_devices[0], True)
            print(f"✅ GPU ERFOLGREICH AKTIVIERT: {physical_devices[0]}")
        except RuntimeError as e:
            print(f"⚠️ GPU Fehler: {e}")
    else:
        print("⚠️ Keine NVIDIA GPU gefunden. Das Training läuft auf der CPU.")
    print("=" * 60)

# =========================================================
# 2. DATEN LADEN
# =========================================================
def load_and_prep_data():
    print("\nLade imputierte kNN-Daten (Train, Val, Test)...")
    train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
    val_df = pd.read_csv(VAL_PATH, low_memory=False)
    test_df = pd.read_csv(TEST_PATH, low_memory=False)

    # Downcasting für schnellere Tensor-Operationen auf der GPU
    X_train = train_df.drop(columns=['order']).astype('float32')
    y_train = train_df['order'].astype('int8')
    
    X_val = val_df.drop(columns=['order']).astype('float32')
    y_val = val_df['order'].astype('int8')
    
    X_test = test_df.drop(columns=['order']).astype('float32')
    y_test = test_df['order'].astype('int8')

    # Class Weights berechnen (Behebt den Majority-Collapse)
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = {classes[0]: weights[0], classes[1]: weights[1]}
    
    print(f"Train Shape: {X_train.shape} | Val Shape: {X_val.shape} | Test Shape: {X_test.shape}")
    print(f"Klassen-Gewichte: {class_weight_dict}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test, class_weight_dict

# =========================================================
# 3. MODELL-ARCHITEKTUR & OPTUNA
# =========================================================
def create_model(trial, input_dim):
    """Baut dynamisch ein Keras-Modell basierend auf Optuna-Vorschlägen."""
    model = Sequential()
    
    n_layers = trial.suggest_int('n_layers', 1, 3)
    
    for i in range(n_layers):
        units = trial.suggest_int(f'n_units_l{i}', 32, 256, step=32)
        
        if i == 0:
            model.add(Dense(units, activation='relu', input_shape=(input_dim,)))
        else:
            model.add(Dense(units, activation='relu'))
            
        dropout_rate = trial.suggest_float(f'dropout_l{i}', 0.2, 0.5)
        model.add(Dropout(dropout_rate))

    # Output Layer
    model.add(Dense(1, activation='sigmoid'))
    
    lr = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=[AUC(name='val_auc')] # Name wichtig für EarlyStopping
    )
    return model

def objective(trial, X_train, y_train, X_val, y_val, class_weight_dict):
    """Optuna Zielfunktion: Trainiert auf Train, validiert auf Val."""
    model = create_model(trial, X_train.shape[1])
    
    early_stop = EarlyStopping(
        monitor='val_val_auc', # Keras hängt bei Validierungs-Metriken oft "val_" davor
        mode='max', 
        patience=5, 
        restore_best_weights=True
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[early_stop],
        verbose=0 # Leise während der Trials
    )
    
    val_auc = max(history.history['val_val_auc'])
    return val_auc

# =========================================================
# 4. HAUPTPROGRAMM
# =========================================================
def main():
    setup_gpu()
    X_train, y_train, X_val, y_val, X_test, y_test, class_weight_dict = load_and_prep_data()
    
    print(f"\n🚀 Starte Neural Architecture Search ({N_TRIALS} Trials)...")
    study = optuna.create_study(direction='maximize', study_name="Keras_Binary_Classification")
    
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_val, y_val, class_weight_dict), 
        n_trials=N_TRIALS
    )
    
    print("\n" + "="*60)
    print(f"🏆 BESTER TRIAL (Val ROC-AUC): {study.best_value:.4f}")
    print("Beste Parameter:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    print("="*60)

    print("\nTrainiere finales Modell mit den besten Parametern...")
    best_model = create_model(study.best_trial, X_train.shape[1])
    early_stop = EarlyStopping(monitor='val_val_auc', mode='max', patience=8, restore_best_weights=True)
    
    best_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Finale Vorhersage auf strikt ungesehenen TEST-Daten
    print("\n" + "="*60)
    print("📊 FINALE EVALUIERUNG AUF TEST-DATEN")
    print("="*60)
    
    y_pred_proba = best_model.predict(X_test, batch_size=BATCH_SIZE).flatten()
    final_auc = roc_auc_score(y_test, y_pred_proba)
    
    y_pred_business = (y_pred_proba >= BUSINESS_THRESHOLD).astype(int)
    
    print(f"\nFinaler ROC-AUC (Test Set): {final_auc:.4f}")
    print(f"(Zum Vergleich: LightGBM-Baseline lag bei ~0.6946)")
    
    print(f"\nBusiness Metriken (Threshold = {BUSINESS_THRESHOLD}):")
    print("-" * 50)
    print(classification_report(y_test, y_pred_business))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred_business))

if __name__ == '__main__':
    # GPU/CUDA Warnungen (Info-Ebene) unterdrücken, nur echte Errors zeigen
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
    main()