import numpy as np
import pandas as pd
import xgboost as xgb
from src.models import XGBoostPredictorFixed

# --- Custom Objective for Sharpe Optimization ---

def sharpe_loss_objective(preds, dtrain):
    """
    Custom objective function for XGBoost to maximize Sharpe Ratio (proxy).
    Minimizes: - (E[w*r] - lambda * E[(w*r)^2])
    Gradient and Hessian derived from Mean-Variance optimization.
    
    Grad = 2 * lambda * w * r^2 - r
    Hess = 2 * lambda * r^2
    """
    labels = dtrain.get_label()
    # preds are weights outputs from the model
    
    # This function expects 'risk_aversion' to be in the closure or global?
    # We will wrap this in a closure inside the train method.
    pass

def sharpe_eval_metric(preds, dtrain):
    """
    Evaluation metric: Annualized Sharpe
    """
    labels = dtrain.get_label()
    # preds are weights
    
    # Calculate portfolio returns: w * r
    portfolio_rets = preds * labels
    
    mean = np.mean(portfolio_rets)
    std = np.std(portfolio_rets)
    
    # Annualized Sharpe
    sharpe = mean / (std + 1e-8) * np.sqrt(252)
    
    return 'Sharpe', sharpe

class SharpeXGBoostPredictor(XGBoostPredictorFixed):
    """
    XGBoost Predictor that optimizes for Sharpe Ratio directly.
    Predicts: Optimal Position Weight (Signed)
    """
    def train(self, train_eng, start_idx=1000, risk_aversion=5000.0):
        print("=" * 70)
        print("TRAINING SHARPE-OPTIMIZED XGBOOST (Core API)")
        print("=" * 70)
        
        # Use recent data logic
        if self.use_recent_only:
            days_to_use = self.recent_years * 252
            train_eng_subset = train_eng.tail(days_to_use).copy()
        else:
            train_eng_subset = train_eng.copy()
            
        X_list = []
        y_list = []
        
        # Valid indices
        valid_indices = [i for i in train_eng_subset.index if i >= start_idx]
        
        for i in valid_indices:
            try:
                features = self.prepare_features(train_eng, i, return_all_features=True)
                # Ensure float32 for XGBoost memory efficiency
                features = features.astype(np.float32)
                
                target = train_eng.loc[i, 'market_forward_excess_returns']
                
                if not np.isnan(target):
                    X_list.append(features[0])
                    y_list.append(target)
            except:
                continue
                
        if len(X_list) < 50:
            print("Not enough data")
            return self

        X = np.array(X_list)
        y = np.array(y_list)
        
        # Replace infs
        X = np.nan_to_num(X, posinf=np.nan, neginf=np.nan)
        
        # Impute
        X = self.feature_imputer.transform(X)
        
        # Select
        X = self.feature_selector.transform(X)
        
        # Scale
        X = self.scaler.fit_transform(X)
        
        # Create DMatrix
        dtrain_matrix = xgb.DMatrix(X, label=y)
        
        # Define objective closure
        def obj_func(preds, dtrain):
            labels = dtrain.get_label()
            grad = 2 * risk_aversion * preds * (labels ** 2) - labels
            hess = 2 * risk_aversion * (labels ** 2)
            hess = np.maximum(hess, 1e-6)
            return grad, hess
        
        # Parameters
        params = {
            'max_depth': 5,
            'eta': 0.03, # learning_rate
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'nthread': 1,
            'seed': 42,
            # 'disable_default_eval_metric': 1 
        }
        
        print(f"Training with Risk Aversion (Lambda): {risk_aversion}")
        
        # Train
        model = xgb.train(
            params,
            dtrain_matrix,
            num_boost_round=300,
            obj=obj_func,
            custom_metric=sharpe_eval_metric,
            evals=[(dtrain_matrix, 'train')],
            verbose_eval=False
        )
        
        self.models['xgb'] = model
        self.is_trained = True
        
        # Evaluate In-Sample Sharpe
        preds_w = model.predict(dtrain_matrix)
        mean_ret = np.mean(preds_w * y)
        std_ret = np.std(preds_w * y)
        is_sharpe = mean_ret / (std_ret + 1e-8) * np.sqrt(252)
        print(f"✅ Sharpe XGB Trained! In-Sample Sharpe: {is_sharpe:.4f} (Mean Ret: {mean_ret*252:.4f}, Vol: {std_ret*np.sqrt(252):.4f})")
        
        return self
    
    def predict_return(self, train_eng, row_idx):
        """
        OVERRIDE: This now returns predicted WEIGHT, not Return.
        Uses Booster.predict(DMatrix)
        """
        if not self.is_trained:
            return 0.0
        
        try:
            features = self.prepare_features(train_eng, row_idx, return_all_features=True)
            features = np.nan_to_num(features, posinf=np.nan, neginf=np.nan)
            features = self.feature_imputer.transform(features)
            features = self.feature_selector.transform(features)
            features = self.scaler.transform(features)
            
            # Create DMatrix for prediction
            dtest = xgb.DMatrix(features)
            
            # Predict
            return self.models['xgb'].predict(dtest)[0]
        except:
            return 0.0
