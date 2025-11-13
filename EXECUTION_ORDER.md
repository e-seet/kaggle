# 📋 Correct Execution Order for advanced_model.ipynb

## ✅ Core Setup (Must Run in Order)

1. **CELL 1**: Import libraries
   - Sets up XGBoost library path for macOS
   - Imports all required packages

2. **CELL 3**: Load data
   - Loads train.csv and test.csv

3. **CELL 5**: Feature engineering
   - Creates lagged, rolling, interaction features
   - Output: `train_eng` DataFrame

4. **CELL 7**: Feature selection
   - Selects best 100 features
   - Output: `selected_features`, `feature_selector`, `feature_imputer`

5. **CELL 9**: AdvancedPredictor class
   - Defines the predictor class
   - Can use ensemble or single models

6. **CELL 11**: AdvancedStrategy class
   - Defines the strategy class
   - Handles allocation and volatility control

7. **CELL 13**: Train model
   - Creates and trains `advanced_predictor`
   - Creates `advanced_strategy`
   - **Output**: Trained model ready for scoring

8. **CELL 14**: Score model (OR use CELL 47-48)
   - Runs backtest and calculates competition score
   - Shows detailed metrics

9. **CELL 16**: Save model
   - Saves trained model to pickle files
   - Only works if scoring was done in CELL 14

## 🚀 Optimization (Run After Core)

10. **CELL 36**: Quick optimization - Scaling factor
    - Tests different scaling factors
    - Finds best `scaling_factor`

11. **CELL 37**: Quick optimization - Volatility target
    - Tests different volatility targets
    - Finds best `target_vol_ratio`

12. **CELL 38**: Retrain with optimized parameters
    - Retrains model with best params from 36-37

13. **CELL 42**: Aggressive optimization
    - Tests many combinations
    - Takes 10-15 minutes

14. **CELL 43**: XGBoost training
    - Trains XGBoost model (if installed)
    - Uses optimized parameters

15. **CELL 45**: High-score strategy
    - Creates enhanced strategy
    - Combines best models and params

## 📊 Quick Scoring (Use Anytime After CELL 11)

**CELL 47**: Import scoring module
- Imports `score_strategy`, `quick_score`, `backtest_strategy`
- **Can run anytime after CELL 11** (after classes are defined)

**CELL 48**: Quick score example
- Shows how to use the scoring functions
- Can score any strategy with one line

## ⚠️ Important Dependencies

- **CELL 9** must run before **CELL 11** (strategy needs predictor)
- **CELL 7** must run before **CELL 9** (predictor needs selected features)
- **CELL 5** must run before **CELL 7** (selection needs engineered features)
- **CELL 3** must run before **CELL 5** (engineering needs data)
- **CELL 1** must run first (imports needed everywhere)

## 💡 Quick Start

**Minimum to get a score:**
1. Run CELL 1, 3, 5, 7, 9, 11, 13, 14
2. Check your score!

**To improve score:**
1. Run CELL 36-37 (quick optimization)
2. Run CELL 38 (retrain)
3. Run CELL 14 again (check new score)
4. If XGBoost installed: Run CELL 43, then CELL 14

**To use quick scoring module:**
1. Run CELL 47 once (imports module)
2. Use `score_strategy()` or `quick_score()` in any cell!

## 🔄 Flexible Order

- **CELL 47-48** can be run anytime after CELL 11
- **CELL 36-45** can be run in any order (optimization cells)
- **CELL 14** can be replaced with CELL 47-48 scoring functions

