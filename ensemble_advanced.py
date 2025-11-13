"""
Advanced Ensemble Methods for Market Prediction

Implements weighted ensembles, stacking, and time-based ensemble weights.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional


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


class TimeBasedEnsemblePredictor:
    """
    Ensemble with time-based weights (recent models get higher weight).
    """
    
    def __init__(self, predictors: List, decay_factor: float = 0.95):
        """
        Args:
            predictors: List of predictors (ordered from oldest to newest)
            decay_factor: Weight decay factor (0.95 = 5% decay per model)
        """
        self.predictors = predictors
        self.decay_factor = decay_factor
        
        # Calculate weights (newer models get higher weights)
        n = len(predictors)
        weights = [decay_factor ** (n - i - 1) for i in range(n)]
        total = sum(weights)
        self.weights = [w / total for w in weights]
        self.is_trained = all(hasattr(p, 'is_trained') and p.is_trained for p in predictors)
    
    def predict_return(self, train_eng, row_idx):
        """Time-weighted average of predictions"""
        predictions = []
        for predictor, weight in zip(self.predictors, self.weights):
            try:
                pred = predictor.predict_return(train_eng, row_idx)
                if not np.isnan(pred):
                    predictions.append(pred * weight)
            except:
                continue
        
        return sum(predictions) if predictions else 0.0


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
    
    def train_meta_learner(self, train_eng, start_idx=1000, end_idx=None):
        """Train meta-learner on base predictor outputs"""
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import RobustScaler
        
        if end_idx is None:
            end_idx = len(train_eng)
        
        # Collect meta-features and targets
        X_meta = []
        y_meta = []
        
        print("Collecting meta-features for stacking...")
        for i in range(start_idx, end_idx):
            try:
                meta_features = self._get_meta_features(train_eng, i)
                target = train_eng.loc[i, 'market_forward_excess_returns']
                
                if not np.isnan(target) and len(meta_features) == len(self.base_predictors):
                    X_meta.append(meta_features)
                    y_meta.append(target)
            except:
                continue
        
        if len(X_meta) < 100:
            print(f"⚠️  Not enough data for meta-learner: {len(X_meta)} samples")
            return
        
        X_meta = np.array(X_meta)
        y_meta = np.array(y_meta)
        
        # Scale meta-features
        scaler = RobustScaler()
        X_meta_scaled = scaler.fit_transform(X_meta)
        
        # Train meta-learner
        if self.meta_learner is None:
            self.meta_learner = Ridge(alpha=1.0)
        
        self.meta_learner.fit(X_meta_scaled, y_meta)
        self.meta_scaler = scaler
        self.is_trained = True
        
        print(f"✅ Meta-learner trained on {len(X_meta)} samples")
    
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
        
        # Get meta-features
        meta_features = self._get_meta_features(train_eng, row_idx)
        meta_features_scaled = self.meta_scaler.transform([meta_features])
        
        return self.meta_learner.predict(meta_features_scaled)[0]


class AdaptiveEnsemblePredictor:
    """
    Adaptive ensemble that adjusts weights based on recent performance.
    """
    
    def __init__(self, predictors: List, lookback_window: int = 100):
        """
        Args:
            predictors: List of predictors
            lookback_window: Window for calculating recent performance
        """
        self.predictors = predictors
        self.lookback_window = lookback_window
        self.performance_history = {i: [] for i in range(len(predictors))}
        self.is_trained = all(hasattr(p, 'is_trained') and p.is_trained for p in predictors)
    
    def update_performance(self, train_eng, row_idx, actual_return):
        """Update performance history for each predictor"""
        for i, predictor in enumerate(self.predictors):
            try:
                pred = predictor.predict_return(train_eng, row_idx)
                if not np.isnan(pred) and not np.isnan(actual_return):
                    error = abs(pred - actual_return)
                    self.performance_history[i].append(error)
                    if len(self.performance_history[i]) > self.lookback_window:
                        self.performance_history[i].pop(0)
            except:
                pass
    
    def _calculate_weights(self):
        """Calculate weights based on inverse of recent errors"""
        weights = []
        for i in range(len(self.predictors)):
            if len(self.performance_history[i]) > 0:
                avg_error = np.mean(self.performance_history[i])
                # Inverse error (lower error = higher weight)
                weight = 1.0 / (avg_error + 1e-8)
            else:
                weight = 1.0 / len(self.predictors)
            weights.append(weight)
        
        # Normalize
        total = sum(weights)
        return [w / total for w in weights] if total > 0 else [1.0 / len(self.predictors)] * len(self.predictors)
    
    def predict_return(self, train_eng, row_idx):
        """Predict using adaptive weights"""
        weights = self._calculate_weights()
        predictions = []
        
        for predictor, weight in zip(self.predictors, weights):
            try:
                pred = predictor.predict_return(train_eng, row_idx)
                if not np.isnan(pred):
                    predictions.append(pred * weight)
            except:
                continue
        
        return sum(predictions) if predictions else 0.0

