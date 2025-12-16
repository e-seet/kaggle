
"""
Ensemble methods for market prediction.
Includes Weighted, Time-Based, Stacked, and Adaptive ensembles.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

class WeightedEnsemblePredictor:
    """
    Weighted ensemble of multiple predictors.
    """
    
    def __init__(self, predictors: List, weights: Optional[List[float]] = None):
        """
        Args:
            predictors: List of predictor objects
            weights: List of weights (will be normalized). If None, equal weights.
        """
        self.predictors = predictors
        if weights is None:
            weights = [1.0 / len(predictors)] * len(predictors)
        
        # Normalize weights
        total_weight = sum(weights)
        self.weights = [w / total_weight for w in weights]
        self.is_trained = all(hasattr(p, 'is_trained') and p.is_trained for p in predictors)
        self.model_type = 'ensemble'
    
    def predict_return(self, train_eng, row_idx):
        """Weighted average of predictions"""
        predictions = []
        for predictor, weight in zip(self.predictors, self.weights):
            try:
                pred = predictor.predict_return(train_eng, row_idx)
                if not np.isnan(pred):
                    predictions.append(pred * weight)
            except:
                continue
        
        return sum(predictions) if predictions else 0.0

    def train(self, *args, **kwargs):
        """Pass-through train to allow conforming to interface"""
        # Ideally should train sub-predictors? 
        # For now assume they are trained or trained separately
        return self


class StackedEnsemblePredictor:
    """
    Stacking ensemble with meta-learner.
    """
    
    def __init__(self, base_predictors: List, meta_learner=None):
        """
        Args:
            base_predictors: List of base predictors
            meta_learner: Meta-learner model (default: Ridge regression)
        """
        self.base_predictors = base_predictors
        self.meta_learner = meta_learner
        self.is_trained = False
        self.meta_features_cache = {}
        self.meta_scaler = None
        self.model_type = 'stacking'
    
    def _get_meta_features(self, train_eng, row_idx):
        """Get predictions from all base predictors as meta-features"""
        if row_idx in self.meta_features_cache:
            return self.meta_features_cache[row_idx]
        
        meta_features = []
        for predictor in self.base_predictors:
            try:
                pred = predictor.predict_return(train_eng, row_idx)
                meta_features.append(pred if not np.isnan(pred) else 0.0)
            except:
                meta_features.append(0.0)
        
        self.meta_features_cache[row_idx] = meta_features
        return meta_features
    
    def train(self, train_eng, start_idx=1000, end_idx=None):
        """Train meta-learner on base predictor outputs"""
        if end_idx is None:
            end_idx = len(train_eng)
        
        # Collect meta-features and targets
        X_meta = []
        y_meta = []
        
        print(f"Collecting meta-features for stacking ({start_idx} to {end_idx})...")
        
        # Using a subset for speed if needed, but for stacking we need good coverage
        # Let's iterate. 
        # Optimization: Batch prediction if possible? 
        # Predictors interface is row-by-row.
        
        valid_indices = [i for i in range(start_idx, end_idx) if i < len(train_eng)]
        
        for i in valid_indices:
            try:
                target = train_eng.loc[i, 'market_forward_excess_returns']
                if np.isnan(target):
                    continue
                    
                meta_features = self._get_meta_features(train_eng, i)
                X_meta.append(meta_features)
                y_meta.append(target)
            except:
                continue
        
        if len(X_meta) < 100:
            print(f"⚠️  Not enough data for meta-learner: {len(X_meta)} samples")
            return self
        
        X_meta = np.array(X_meta)
        y_meta = np.array(y_meta)
        
        # Scale meta-features
        self.meta_scaler = RobustScaler()
        X_meta_scaled = self.meta_scaler.fit_transform(X_meta)
        
        # Train meta-learner
        if self.meta_learner is None:
            self.meta_learner = Ridge(alpha=1.0)
        
        self.meta_learner.fit(X_meta_scaled, y_meta)
        self.is_trained = True
        
        print(f"✅ Meta-learner trained on {len(X_meta)} samples")
        return self
    
    def predict_return(self, train_eng, row_idx):
        """Predict using meta-learner"""
        if not self.is_trained:
            # Fallback to simple average
            predictions = []
            for predictor in self.base_predictors:
                try:
                    pred = predictor.predict_return(train_eng, row_idx)
                    if not np.isnan(pred):
                        predictions.append(pred)
                except:
                    continue
            return np.mean(predictions) if predictions else 0.0
        
        try:
            # Get meta-features
            meta_features = self._get_meta_features(train_eng, row_idx)
            meta_features_scaled = self.meta_scaler.transform([meta_features])
            
            return self.meta_learner.predict(meta_features_scaled)[0]
        except:
            return 0.0
