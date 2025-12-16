
import numpy as np
import pandas as pd
import xgboost as xgb
from src.models import XGBoostPredictorFixed

class VolatilityPredictor(XGBoostPredictorFixed):
    """
    Predicts future realized volatility (e.g. 20-day standard deviation).
    Used to adjust leverage ex-ante.
    """
    def __init__(self, selected_features, feature_selector, feature_imputer, 
                 model_type='vol_xgb', seed=42):
        super().__init__(selected_features, feature_selector, feature_imputer, model_type=model_type)
        self.seed = seed
        
    def train(self, train_eng, start_idx=1000, target_col='target_vol_20'):
        print("=" * 70)
        print(f"TRAINING VOLATILITY PREDICTOR (Target: {target_col})")
        print("=" * 70)
        
        X_list = []
        y_list = []
        
        # We need to ensure 'target_vol_20' exists in train_eng before calling this
        valid_indices = [i for i in train_eng.index if i >= start_idx]
        
        for i in valid_indices:
            try:
                # Prepare features (same features as return model, or maybe subset?)
                # Using same features is fine for XGB
                features = self.prepare_features(train_eng, i, return_all_features=True)
                target = train_eng.loc[i, target_col]
                
                if not np.isnan(target):
                    X_list.append(features[0])
                    y_list.append(target)
            except: continue
            
        X = np.array(X_list)
        y = np.array(y_list) # Volatility is always positive
        
        # Clean
        X = np.nan_to_num(X, posinf=np.nan, neginf=np.nan)
        X = self.feature_imputer.fit_transform(X)
        X = self.feature_selector.transform(X)
        X = self.scaler.fit_transform(X)
        
        print(f"Training on {len(X)} samples...")
        
        # Volatility specific params (Regression, but maybe different loss?)
        # Squared error is fine. Gamma/Poisson might be better for variance but let's stick to simple.
        params = {
            'n_estimators': 300,
            'learning_rate': 0.05,
            'max_depth': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'reg:squarederror',
            'random_state': self.seed,
            'n_jobs': 1
        }
        
        model = xgb.XGBRegressor(**params)
        model.fit(X, y)
        self.models['vol_xgb'] = model
        self.is_trained = True
        print("✅ Volatility Predictor Trained!")
        return self

    def predict_volatility(self, train_eng, row_idx):
        if not self.is_trained:
            return 0.15 # Default 15% vol
        
        try:
            # Reusing predict_return logic but returning vol
            features = self.prepare_features(train_eng, row_idx, return_all_features=True)
            features = np.nan_to_num(features, posinf=np.nan, neginf=np.nan)
            features = self.feature_imputer.transform(features)
            features = self.feature_selector.transform(features)
            features = self.scaler.transform(features)
            
            vol_pred = self.models['vol_xgb'].predict(features)[0]
            return max(0.01, vol_pred) # Floor at 1%
        except:
            return 0.15
