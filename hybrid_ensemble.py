"""
Hybrid Ensemble: XGBoost + LSTM Combination

Combines feature-based (XGBoost) and sequence-based (LSTM) predictions.
"""

import numpy as np
import pandas as pd
from typing import Optional


class HybridEnsemblePredictor:
    """
    Combines XGBoost (feature-based) and LSTM (sequence-based) predictions.
    """
    
    def __init__(self, xgb_predictor, lstm_predictor, xgb_weight=0.6, lstm_weight=0.4):
        """
        Args:
            xgb_predictor: XGBoost predictor (feature-based)
            lstm_predictor: LSTM predictor (sequence-based)
            xgb_weight: Weight for XGBoost prediction
            lstm_weight: Weight for LSTM prediction
        """
        self.xgb_predictor = xgb_predictor
        self.lstm_predictor = lstm_predictor
        
        # Normalize weights
        total = xgb_weight + lstm_weight
        self.xgb_weight = xgb_weight / total
        self.lstm_weight = lstm_weight / total
        
        self.is_trained = (
            hasattr(xgb_predictor, 'is_trained') and xgb_predictor.is_trained and
            hasattr(lstm_predictor, 'is_trained') and lstm_predictor.is_trained
        )
    
    def predict_return(self, train_eng, row_idx):
        """Weighted combination of XGBoost and LSTM predictions"""
        xgb_pred = 0.0
        lstm_pred = 0.0
        
        # Get XGBoost prediction
        try:
            xgb_pred = self.xgb_predictor.predict_return(train_eng, row_idx)
            if np.isnan(xgb_pred):
                xgb_pred = 0.0
        except:
            xgb_pred = 0.0
        
        # Get LSTM prediction
        try:
            lstm_pred = self.lstm_predictor.predict_return(train_eng, row_idx)
            if np.isnan(lstm_pred):
                lstm_pred = 0.0
        except:
            lstm_pred = 0.0
        
        # Weighted combination
        combined = xgb_pred * self.xgb_weight + lstm_pred * self.lstm_weight
        return combined


class AdaptiveHybridEnsemblePredictor:
    """
    Hybrid ensemble with adaptive weights based on recent performance.
    """
    
    def __init__(self, xgb_predictor, lstm_predictor, lookback_window=100):
        """
        Args:
            xgb_predictor: XGBoost predictor
            lstm_predictor: LSTM predictor
            lookback_window: Window for calculating recent performance
        """
        self.xgb_predictor = xgb_predictor
        self.lstm_predictor = lstm_predictor
        self.lookback_window = lookback_window
        
        self.xgb_errors = []
        self.lstm_errors = []
        self.is_trained = (
            hasattr(xgb_predictor, 'is_trained') and xgb_predictor.is_trained and
            hasattr(lstm_predictor, 'is_trained') and lstm_predictor.is_trained
        )
    
    def update_performance(self, train_eng, row_idx, actual_return):
        """Update performance history"""
        # XGBoost error
        try:
            xgb_pred = self.xgb_predictor.predict_return(train_eng, row_idx)
            if not np.isnan(xgb_pred) and not np.isnan(actual_return):
                self.xgb_errors.append(abs(xgb_pred - actual_return))
                if len(self.xgb_errors) > self.lookback_window:
                    self.xgb_errors.pop(0)
        except:
            pass
        
        # LSTM error
        try:
            lstm_pred = self.lstm_predictor.predict_return(train_eng, row_idx)
            if not np.isnan(lstm_pred) and not np.isnan(actual_return):
                self.lstm_errors.append(abs(lstm_pred - actual_return))
                if len(self.lstm_errors) > self.lookback_window:
                    self.lstm_errors.pop(0)
        except:
            pass
    
    def _calculate_weights(self):
        """Calculate adaptive weights based on recent performance"""
        if len(self.xgb_errors) == 0 and len(self.lstm_errors) == 0:
            return 0.6, 0.4  # Default weights
        
        if len(self.xgb_errors) == 0:
            return 0.3, 0.7  # Favor LSTM if XGBoost has no history
        
        if len(self.lstm_errors) == 0:
            return 0.7, 0.3  # Favor XGBoost if LSTM has no history
        
        # Inverse error weighting
        xgb_avg_error = np.mean(self.xgb_errors)
        lstm_avg_error = np.mean(self.lstm_errors)
        
        xgb_weight = 1.0 / (xgb_avg_error + 1e-8)
        lstm_weight = 1.0 / (lstm_avg_error + 1e-8)
        
        # Normalize
        total = xgb_weight + lstm_weight
        return xgb_weight / total, lstm_weight / total
    
    def predict_return(self, train_eng, row_idx):
        """Predict with adaptive weights"""
        xgb_weight, lstm_weight = self._calculate_weights()
        
        xgb_pred = 0.0
        lstm_pred = 0.0
        
        try:
            xgb_pred = self.xgb_predictor.predict_return(train_eng, row_idx)
            if np.isnan(xgb_pred):
                xgb_pred = 0.0
        except:
            xgb_pred = 0.0
        
        try:
            lstm_pred = self.lstm_predictor.predict_return(train_eng, row_idx)
            if np.isnan(lstm_pred):
                lstm_pred = 0.0
        except:
            lstm_pred = 0.0
        
        return xgb_pred * xgb_weight + lstm_pred * lstm_weight

