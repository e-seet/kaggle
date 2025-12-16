
import pandas as pd
import numpy as np
import pickle
import sys
import os

# Fix macOS deadlock
os.environ['OMP_NUM_THREADS'] = '1'

import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

# Add current directory to path
sys.path.append(os.getcwd())

from src.features import AdvancedFeatureEngineer
from src.stochastic_features import StochasticFeatureEngineer
from src.models import select_best_features, XGBoostPredictorFixed, AdvancedPredictor
from src.models_dl import MLPPredictor

from src.ensembles import StackedEnsemblePredictor
from src.strategy import AdvancedStrategy
from src.utils import score_strategy

print("🚀 STARTING SHARPE MAXIMIZATION TRAINING")
print("Objective: Train model to predict Risk-Adjusted Return (Sharpe) directly.")

# 1. Load Data
train_df = pd.read_csv('train.csv')
fe = AdvancedFeatureEngineer()
train_eng = fe.engineer_features(train_df)
sfe = StochasticFeatureEngineer(verbose=False)
train_eng = sfe.engineer_features(train_eng)

# 2. TARGET SWAP MAGIC
# We want to train on 'target_sharpe', but our classes look for 'market_forward_excess_returns'.
# So we swap them!
print("\n🔄 Swapping Target to 'target_sharpe'...")
train_eng['true_return_target'] = train_eng['market_forward_excess_returns'] # Backup
train_eng['market_forward_excess_returns'] = train_eng['target_sharpe'] # Swap

# 3. Feature Selection (on Sharpe Target!)
# This is powerful: we select features that predict EFFICIENCY, not just return.
selected_features, feature_selector, feature_imputer = select_best_features(
    train_eng, 
    n_features=150, 
    method='mutual_info' 
)

# 4. Train XGBoost (Sharpe Predictor)
print("Training Sharpe-XGBoost...")
best_xgb_params = {
    'n_estimators': 500, # More trees for harder target
    'learning_rate': 0.05, 
    'max_depth': 6, 
    'subsample': 0.8, 
    'colsample_bytree': 0.8, 
    'reg_alpha': 1.0, 
    'reg_lambda': 10.0, # Higher reg purely for noise control in Sharpe
    'random_state': 42,
    'n_jobs': 1 
}

# We define custom train function again because XGBoostPredictorFixed is hard-coded with 'best_xgb_params'?
# No, we can modify the class instance or just use the class directly if we pass params?
# The class hard-codes params inside 'train'. 
# Let's subclass to override or just patch the Train method.
# Patching is easiest for a script.

class SharpeXGB(XGBoostPredictorFixed):
    def train(self, train_eng, start_idx=1000):
        # ... (standard prep code) ...
        # Just use super().train? 
        # But super hardcodes params.
        # We want custom params for Sharpe.
        # Let's copy-paste logic quickly.
        print("Training Custom Sharpe XGB...")
        X_list = []
        y_list = []
        valid_indices = [i for i in train_eng.index if i >= start_idx]
        for i in valid_indices:
            try:
                feats = self.prepare_features(train_eng, i, return_all_features=True)
                target = train_eng.loc[i, 'market_forward_excess_returns'] # This is Sharpe now!
                if not np.isnan(target):
                    X_list.append(feats[0])
                    y_list.append(target)
            except: continue
        
        X = np.array(X_list)
        y = np.array(y_list)
        X = np.nan_to_num(X, posinf=np.nan, neginf=np.nan)
        X = self.feature_imputer.fit_transform(X)
        X = self.feature_selector.transform(X)
        X = self.scaler.fit_transform(X)
        
        model = xgb.XGBRegressor(**best_xgb_params)
        model.fit(X, y)
        self.models['xgb'] = model
        self.is_trained = True
        print("✅ Sharpe XGB Trained!")
        return self

xgb_sharpe = SharpeXGB(selected_features, feature_selector, feature_imputer, model_type='custom')
xgb_sharpe.train(train_eng, start_idx=1000)

# Optional: Train basic RF as stabilizer?
print("Training Stabilizer RF...")
rf_base = AdvancedPredictor(selected_features, feature_selector, feature_imputer, model_type='rf_only')
rf_base.train(train_eng, start_idx=1000)

# Stack?
# The RF predicts Sharpe too (because of Swap).
# Stack predicts Sharpe.
print("Stacking...")
stack = StackedEnsemblePredictor([xgb_sharpe, rf_base], Ridge(alpha=1.0))
stack.train(train_eng, start_idx=2000)

# 5. RESTORE TARGET for Evaluation
print("\n🔄 Restoring True Return Target for Scoring...")
train_eng['market_forward_excess_returns'] = train_eng['true_return_target']

# 6. Strategy
# We predict Sharpe. 
# Allocation = Prediction * Scaling.
# If Prediction ~ 0.1 (Sharpe), Allocation = 0.1 * Scaling.
# To get Allocation 1.0, Scaling needs to be ~10.
strategy = AdvancedStrategy(
    predictor=stack,
    target_vol_ratio=1.5, # Unused really if we scale manually
    scaling_factor=5.0, # As per 9.11 score screenshot
    max_allocation=2.0 
)

score, metrics = score_strategy(train_eng, strategy, start_idx=1000)
print(f"SHARPE MODEL SCORE: {score}")

with open('sharpe_strategy.pkl', 'wb') as f:
    pickle.dump(strategy, f)
print("✅ Saved sharpe_strategy.pkl")
