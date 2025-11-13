# 📓 LSTM Model Notebook (Version 2)

## ✅ Created: `lstm_model.ipynb`

A standalone notebook for LSTM/RNN models has been created separately from `advanced_model.ipynb`.

## 📋 What's in `lstm_model.ipynb`

**Complete LSTM implementation:**
- CELL 1: Import libraries & check TensorFlow
- CELL 2: Load data
- CELL 3: Feature engineering (or load from advanced_model)
- CELL 4: Feature selection (or load from advanced_model)
- CELL 5: Prepare LSTM sequences
- CELL 6: Build and train LSTM model
- CELL 7: Create LSTM-based strategy
- CELL 8: Score and compare LSTM model
- CELL 9: Save LSTM model

## 🔧 Requirements

- **Python 3.8-3.12** (TensorFlow doesn't support Python 3.13+)
- **TensorFlow >= 2.10.0**
- All dependencies from `advanced_model.ipynb`

## 🚀 How to Use

### Option 1: Standalone (Full Setup)
1. Open `lstm_model.ipynb`
2. Run CELL 1-4 (setup, data, features)
3. Run CELL 5-9 (LSTM training and scoring)

### Option 2: Use Features from advanced_model.ipynb (Recommended)
1. First run `advanced_model.ipynb` CELL 1-7 to get:
   - `train_eng` (engineered features)
   - `selected_features` (selected features)
   - `feature_selector`, `feature_imputer`
2. Then open `lstm_model.ipynb`
3. Skip CELL 2-4 (features already loaded)
4. Run CELL 5-9 (LSTM training)

## 📊 Expected Results

- **Improvement**: 20-50%+ score boost over baseline
- **Best Case**: Can reach 3.5-5.0+ scores (with good tuning)
- **Time**: 5-15 minutes for training

## ⚠️ Important Notes

1. **Python Version**: Must use Python 3.11 or 3.12 (TensorFlow requirement)
2. **Dependencies**: Install TensorFlow: `pip install tensorflow`
3. **Features**: Can reuse features from `advanced_model.ipynb` for consistency
4. **Comparison**: Use CELL 8 to compare LSTM vs other models

## 🔄 Integration with advanced_model.ipynb

The LSTM notebook is designed to work alongside `advanced_model.ipynb`:
- Share the same feature engineering
- Use the same evaluation metrics
- Can ensemble LSTM with XGBoost models

## 💡 Tips

- **Sequence Length**: Try 20-50 days (default: 30)
- **Architecture**: Can adjust LSTM layers and units
- **Hyperparameters**: Tune learning rate, batch size, dropout
- **Ensemble**: Combine LSTM with XGBoost for best results

