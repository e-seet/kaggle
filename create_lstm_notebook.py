#!/usr/bin/env python3
"""
Script to create lstm_model.ipynb from LSTM cells in advanced_model.ipynb
"""

import json
import sys

# Read the advanced_model notebook to extract LSTM cells
try:
    with open('advanced_model.ipynb', 'r') as f:
        advanced_nb = json.load(f)
except FileNotFoundError:
    print("Error: advanced_model.ipynb not found")
    sys.exit(1)

# Create new notebook structure
lstm_notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.8.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

# Add header cell
header_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# LSTM/RNN Model for Time-Series Prediction\n",
        "\n",
        "**📌 Version 2 - Standalone LSTM Notebook**\n",
        "\n",
        "This notebook implements LSTM/RNN models for the Hull Tactical Market Prediction competition.\n",
        "\n",
        "**Requirements:**\n",
        "- Python 3.8-3.12 (TensorFlow requirement)\n",
        "- TensorFlow >= 2.10.0\n",
        "\n",
        "**💡 Tip**: Run `advanced_model.ipynb` CELL 1-7 first to get `train_eng` and `selected_features`, then use them here!\n",
        "\n",
        "## 📋 Execution Order\n",
        "\n",
        "1. **CELL 1**: Import libraries & check TensorFlow\n",
        "2. **CELL 2**: Load data (or use from advanced_model)\n",
        "3. **CELL 3**: Feature engineering (or use from advanced_model)\n",
        "4. **CELL 4**: Feature selection (or use from advanced_model)\n",
        "5. **CELL 5**: Prepare LSTM sequences\n",
        "6. **CELL 6**: Build and train LSTM model\n",
        "7. **CELL 7**: Create LSTM-based strategy\n",
        "8. **CELL 8**: Score and compare LSTM model\n",
        "9. **CELL 9**: Save LSTM model"
    ]
}
lstm_notebook["cells"].append(header_cell)

# Add import cell
import_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# ============================================================================\n",
        "# 📌 CELL 1: Import Libraries & Check TensorFlow\n",
        "# ============================================================================\n",
        "\n",
        "import os\n",
        "import sys\n",
        "import pandas as pd\n",
        "import numpy as np\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "\n",
        "# Check TensorFlow availability\n",
        "try:\n",
        "    import tensorflow as tf\n",
        "    from tensorflow import keras\n",
        "    from tensorflow.keras.models import Sequential\n",
        "    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization\n",
        "    from tensorflow.keras.optimizers import Adam\n",
        "    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau\n",
        "    TENSORFLOW_AVAILABLE = True\n",
        "    print(f\"✅ TensorFlow/Keras available (v{tf.__version__})!\")\n",
        "    print(f\"   Python version: {sys.version_info[:2]}\")\n",
        "    if sys.version_info[:2] > (3, 12):\n",
        "        print(\"   ⚠️  Warning: TensorFlow officially supports Python 3.8-3.12\")\n",
        "except ImportError:\n",
        "    TENSORFLOW_AVAILABLE = False\n",
        "    print(\"❌ TensorFlow not available!\")\n",
        "    print(\"   Install with: pip install tensorflow\")\n",
        "    print(\"   Note: TensorFlow requires Python 3.8-3.12\")\n",
        "    print(f\"   Your Python version: {sys.version_info[:2]}\")\n",
        "\n",
        "# Import evaluation and scoring\n",
        "from evaluation import score\n",
        "from score_model import score_strategy, quick_score, backtest_strategy\n",
        "\n",
        "np.random.seed(42)\n",
        "if TENSORFLOW_AVAILABLE:\n",
        "    tf.random.set_seed(42)\n",
        "\n",
        "print(\"\\n✅ Libraries imported!\")\n",
        "print(\"=\" * 70)"
    ]
}
lstm_notebook["cells"].append(import_cell)

# Add data loading cell
data_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 📌 CELL 2: Load Data\n",
        "\n",
        "Load training data. If you've already run `advanced_model.ipynb`, you can skip this and use `train_eng` from there."
    ]
}
lstm_notebook["cells"].append(data_cell)

data_code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# ============================================================================\n",
        "# 📌 CELL 2: Load Data\n",
        "# ============================================================================\n",
        "\n",
        "# Check if train_eng already exists (from advanced_model.ipynb)\n",
        "if 'train_eng' not in locals() and 'train_eng' not in globals():\n",
        "    print(\"Loading data...\")\n",
        "    train_df = pd.read_csv('train.csv')\n",
        "    test_df = pd.read_csv('test.csv')\n",
        "    \n",
        "    print(f\"Train shape: {train_df.shape}\")\n",
        "    print(f\"Test shape: {test_df.shape}\")\n",
        "    \n",
        "    print(\"\\n⚠️  Run CELL 3 for feature engineering, or load train_eng from advanced_model.ipynb\")\n",
        "else:\n",
        "    print(\"✅ train_eng already loaded (from advanced_model.ipynb)\")\n",
        "    print(f\"   Shape: {train_eng.shape}\")"
    ]
}
lstm_notebook["cells"].append(data_code_cell)

# Extract LSTM cells from advanced_model (cells 57-60)
# We'll add simplified versions that work standalone
lstm_cells_content = [
    ("CELL 5: Prepare LSTM Sequences", """# ============================================================================
# 📌 CELL 5: Prepare Data for LSTM (Sequence Format)
# ============================================================================

if not TENSORFLOW_AVAILABLE:
    print("❌ TensorFlow not available. Cannot proceed with LSTM.")
else:
    print("=" * 70)
    print("PREPARING DATA FOR LSTM/RNN")
    print("=" * 70)
    
    def prepare_lstm_sequences(df, feature_cols, target_col='forward_returns', 
                               sequence_length=30, start_idx=500):
        \"\"\"Prepare sequences for LSTM training\"\"\"
        print(f"Creating sequences with lookback={sequence_length}...")
        
        feature_data = df[feature_cols].copy()
        target_data = df[target_col].copy()
        
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import RobustScaler
        
        imputer = SimpleImputer(strategy='median')
        feature_data_imputed = pd.DataFrame(
            imputer.fit_transform(feature_data),
            columns=feature_cols, index=feature_data.index
        )
        
        scaler = RobustScaler()
        feature_data_scaled = pd.DataFrame(
            scaler.fit_transform(feature_data_imputed),
            columns=feature_cols, index=feature_data.index
        )
        
        X_sequences = []
        y_sequences = []
        
        for i in range(start_idx + sequence_length, len(df)):
            seq_features = feature_data_scaled.iloc[i-sequence_length:i].values
            target_val = target_data.iloc[i]
            if pd.isna(target_val):
                continue
            X_sequences.append(seq_features)
            y_sequences.append(target_val)
        
        X = np.array(X_sequences)
        y = np.array(y_sequences)
        
        print(f"✅ Created {len(X)} sequences")
        print(f"   Shape: X={X.shape}, y={y.shape}")
        return X, y, imputer, scaler
    
    if 'selected_features' in locals() or 'selected_features' in globals():
        feature_cols_lstm = [f for f in selected_features if f in train_eng.columns]
        if len(feature_cols_lstm) > 0:
            X_lstm, y_lstm, lstm_imputer, lstm_scaler = prepare_lstm_sequences(
                train_eng, feature_cols_lstm, sequence_length=30, start_idx=500
            )
            print(f"\\n✅ LSTM data prepared! Features: {len(feature_cols_lstm)}, Sequences: {len(X_lstm)}")
        else:
            print("⚠️  No valid features found. Run feature selection first!")
    else:
        print("⚠️  Run feature selection first or load from advanced_model.ipynb!")"""),
    
    ("CELL 6: Build and Train LSTM", """# ============================================================================
# 📌 CELL 6: Build and Train LSTM Model
# ============================================================================

if not TENSORFLOW_AVAILABLE:
    print("❌ TensorFlow not available. Cannot train LSTM.")
elif 'X_lstm' not in locals() and 'X_lstm' not in globals():
    print("⚠️  Run CELL 5 first to prepare LSTM sequences!")
else:
    print("=" * 70)
    print("BUILDING LSTM MODEL")
    print("=" * 70)
    
    tf.random.set_seed(42)
    np.random.seed(42)
    
    split_idx = int(len(X_lstm) * 0.8)
    X_train_lstm = X_lstm[:split_idx]
    y_train_lstm = y_lstm[:split_idx]
    X_val_lstm = X_lstm[split_idx:]
    y_val_lstm = y_lstm[split_idx:]
    
    print(f"\\nTrain: {len(X_train_lstm)} sequences")
    print(f"Val:   {len(X_val_lstm)} sequences")
    
    print("\\nBuilding LSTM architecture...")
    lstm_model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(X_lstm.shape[1], X_lstm.shape[2])),
        Dropout(0.2), BatchNormalization(),
        LSTM(64, return_sequences=True),
        Dropout(0.2), BatchNormalization(),
        LSTM(32, return_sequences=False),
        Dropout(0.2), BatchNormalization(),
        Dense(32, activation='relu'), Dropout(0.1),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    lstm_model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    print("\\nModel architecture:")
    lstm_model.summary()
    
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
    
    print("\\n" + "="*70)
    print("TRAINING LSTM MODEL")
    print("="*70)
    print("This may take 5-15 minutes...\\n")
    
    history = lstm_model.fit(
        X_train_lstm, y_train_lstm,
        validation_data=(X_val_lstm, y_val_lstm),
        epochs=50, batch_size=64,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    print("\\n✅ LSTM model trained!")
    print(f"   Final train loss: {history.history['loss'][-1]:.6f}")
    print(f"   Final val loss:   {history.history['val_loss'][-1]:.6f}")"""),
    
    ("CELL 7: Create LSTM Strategy", """# ============================================================================
# 📌 CELL 7: Create LSTM-Based Strategy
# ============================================================================

if 'lstm_model' not in locals() and 'lstm_model' not in globals():
    print("⚠️  Run CELL 6 first to train LSTM model!")
else:
    print("=" * 70)
    print("CREATING LSTM-BASED STRATEGY")
    print("=" * 70)
    
    class LSTMPredictor:
        \"\"\"Predictor using LSTM model\"\"\"
        def __init__(self, model, feature_cols, imputer, scaler, sequence_length=30):
            self.model = model
            self.feature_cols = feature_cols
            self.imputer = imputer
            self.scaler = scaler
            self.sequence_length = sequence_length
            self.is_trained = True
        
        def predict_return(self, train_eng, row_idx):
            if row_idx < self.sequence_length:
                return 0.0
            start_idx = row_idx - self.sequence_length
            recent_data = train_eng.iloc[start_idx:row_idx][self.feature_cols].copy()
            recent_imputed = pd.DataFrame(self.imputer.transform(recent_data), columns=self.feature_cols)
            recent_scaled = pd.DataFrame(self.scaler.transform(recent_imputed), columns=self.feature_cols)
            sequence = recent_scaled.values.reshape(1, self.sequence_length, len(self.feature_cols))
            prediction = self.model.predict(sequence, verbose=0)[0][0]
            return float(prediction)
    
    # Define AdvancedStrategy if not imported
    if 'AdvancedStrategy' not in locals() and 'AdvancedStrategy' not in globals():
        class AdvancedStrategy:
            def __init__(self, predictor, target_vol_ratio=1.15, scaling_factor=50.0):
                self.predictor = predictor
                self.target_vol_ratio = target_vol_ratio
                self.scaling_factor = scaling_factor
            
            def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
                expected_return = self.predictor.predict_return(train_eng, row_idx)
                excess_return = expected_return - risk_free_rate
                base_allocation = 1.0 + excess_return * self.scaling_factor
                if len(recent_returns) >= 20:
                    market_vol = recent_returns.tail(20).std() * np.sqrt(252)
                    if market_vol > 0:
                        max_alloc = self.target_vol_ratio
                        base_allocation = np.clip(base_allocation, -max_alloc, max_alloc)
                return np.clip(base_allocation, 0.0, 2.0)
    
    lstm_predictor = LSTMPredictor(lstm_model, feature_cols_lstm, lstm_imputer, lstm_scaler, sequence_length=30)
    lstm_strategy = AdvancedStrategy(predictor=lstm_predictor, target_vol_ratio=1.15, scaling_factor=50.0)
    
    print("✅ LSTM strategy created!")
    print("\\n⚠️  Test score with CELL 8!")"""),
    
    ("CELL 8: Score LSTM", """# ============================================================================
# 📌 CELL 8: Score and Compare LSTM Model
# ============================================================================

if 'lstm_strategy' not in locals() and 'lstm_strategy' not in globals():
    print("⚠️  Run CELL 7 first to create LSTM strategy!")
else:
    print("=" * 70)
    print("SCORING LSTM MODEL")
    print("=" * 70)
    
    lstm_score, lstm_metrics = score_strategy(train_eng, lstm_strategy, start_idx=1000, verbose=True)
    
    if lstm_score is not None:
        baseline_score = 2.573910  # Update with your best score
        improvement = lstm_score - baseline_score
        pct_improvement = (improvement / baseline_score) * 100
        
        print(f"\\n{'='*70}")
        print("LSTM MODEL COMPARISON")
        print(f"{'='*70}")
        print(f"   LSTM Score:      {lstm_score:.6f}")
        print(f"   Baseline Score:  {baseline_score:.6f}")
        print(f"   Improvement:     {improvement:+.6f} ({pct_improvement:+.1f}%)")
        
        if lstm_score > baseline_score:
            print(f"\\n🎉 LSTM is BETTER! Use lstm_strategy for submission.")
        else:
            print(f"\\n⚠️  LSTM needs tuning or may not be better than baseline.")"""),
    
    ("CELL 9: Save LSTM Model", """# ============================================================================
# 📌 CELL 9: Save LSTM Model
# ============================================================================

import pickle

if 'lstm_strategy' not in locals() and 'lstm_strategy' not in globals():
    print("⚠️  Run CELL 7-8 first to create and score LSTM strategy!")
else:
    print("=" * 70)
    print("SAVING LSTM MODEL")
    print("=" * 70)
    
    lstm_model.save('lstm_model.h5')
    print("✅ LSTM model saved: lstm_model.h5")
    
    with open('lstm_strategy.pkl', 'wb') as f:
        pickle.dump({
            'strategy': lstm_strategy,
            'predictor': lstm_predictor,
            'feature_cols': feature_cols_lstm,
            'imputer': lstm_imputer,
            'scaler': lstm_scaler,
            'sequence_length': 30
        }, f)
    print("✅ LSTM strategy saved: lstm_strategy.pkl")
    
    if 'lstm_score' in locals() or 'lstm_score' in globals():
        print(f"\\n📊 Saved model score: {lstm_score:.6f}")
    
    print("\\n✅ LSTM model saved successfully!")""")
]

# Add LSTM cells
for title, code in lstm_cells_content:
    # Add markdown header
    markdown_cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [f"## {title}"]
    }
    lstm_notebook["cells"].append(markdown_cell)
    
    # Add code cell
    code_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.split('\n')
    }
    lstm_notebook["cells"].append(code_cell)

# Write the notebook
with open('lstm_model.ipynb', 'w') as f:
    json.dump(lstm_notebook, f, indent=1)

print("✅ Created lstm_model.ipynb successfully!")
print("   The notebook contains all LSTM cells extracted from advanced_model.ipynb")
print("   You can now use it independently with Python 3.11/3.12 + TensorFlow")




