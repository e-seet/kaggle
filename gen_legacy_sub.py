
import pandas as pd
import pickle
import sys
import os
import warnings
warnings.filterwarnings('ignore')

from src.features import AdvancedFeatureEngineer
from src.stochastic_features import StochasticFeatureEngineer
from src.utils import backtest_strategy

# Helper for unpickling
from src.strategy import AdvancedStrategy
# Add other imports if needed by pickle

from src.models import XGBoostPredictorFixed
import xgboost as xgb
import numpy as np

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
        
        model = xgb.XGBRegressor(**best_xgb_params)
        model.fit(X, y)
        self.models['xgb'] = model
        self.is_trained = True
        print("✅ Sharpe XGB Trained!")
        return self

def main():
    print("Loading Data...")
    train_df = pd.read_csv('train.csv')
    fe = AdvancedFeatureEngineer()
    train_eng = fe.engineer_features(train_df)
    sfe = StochasticFeatureEngineer(verbose=False)
    train_eng = sfe.engineer_features(train_eng)

    path = 'Legacy_Candidate/high_score_strategy.pkl'
    print(f"Loading {path}...")
    with open(path, 'rb') as f:
        strat = pickle.load(f)
    
    print("Backtesting...")
    bt = backtest_strategy(train_eng, strat, start_idx=1000)
    
    # Create DF
    if 'time_id' in train_eng.columns:
        t_id = train_eng.loc[bt.index, 'time_id']
    else:
        t_id = 0
            
    sub = pd.DataFrame({
        'date_id': train_eng.loc[bt.index, 'date_id'],
        'time_id': t_id,
        'target': bt['allocation']
    })
    
    out_path = 'Legacy_Candidate/submission_high_score.csv'
    sub.to_csv(out_path, index=False)
    print(f"Saved {out_path}")

if __name__ == '__main__':
    main()
