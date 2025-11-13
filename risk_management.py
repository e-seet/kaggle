"""
Advanced Risk Management for Market Prediction

Implements Kelly Criterion, VaR constraints, and maximum drawdown limits.
"""

import numpy as np
import pandas as pd
from typing import Optional


class KellyCriterionStrategy:
    """
    Strategy using Kelly Criterion for optimal position sizing.
    Kelly fraction = (p * b - q) / b
    where p = win probability, q = loss probability, b = win/loss ratio
    """
    
    def __init__(self, predictor, base_strategy, kelly_fraction=0.25):
        """
        Args:
            predictor: Model predictor
            base_strategy: Base strategy to get allocation from
            kelly_fraction: Fraction of Kelly to use (0.25 = quarter Kelly, safer)
        """
        self.predictor = predictor
        self.base_strategy = base_strategy
        self.kelly_fraction = kelly_fraction
        self.return_history = []
        self.prediction_history = []
        self.is_trained = True
    
    def estimate_kelly(self, lookback=100):
        """Estimate Kelly fraction from recent performance"""
        if len(self.return_history) < 20 or len(self.prediction_history) < 20:
            return 0.5  # Default conservative
        
        # Calculate win rate and average win/loss
        recent_returns = self.return_history[-lookback:]
        recent_preds = self.prediction_history[-lookback:]
        
        wins = [r for r, p in zip(recent_returns, recent_preds) if (p > 0 and r > 0) or (p < 0 and r < 0)]
        losses = [r for r, p in zip(recent_returns, recent_preds) if (p > 0 and r < 0) or (p < 0 and r > 0)]
        
        if len(wins) == 0 or len(losses) == 0:
            return 0.5
        
        p = len(wins) / len(recent_returns)  # Win probability
        q = 1 - p  # Loss probability
        
        avg_win = np.mean([abs(w) for w in wins]) if wins else 0.001
        avg_loss = np.mean([abs(l) for l in losses]) if losses else 0.001
        
        b = avg_win / avg_loss if avg_loss > 0 else 1.0  # Win/loss ratio
        
        # Kelly fraction
        kelly = (p * b - q) / b if b > 0 else 0.5
        
        # Apply safety fraction and clip
        kelly = max(0.1, min(0.9, kelly * self.kelly_fraction))
        return kelly
    
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        """Predict allocation using Kelly Criterion"""
        # Get base allocation
        base_allocation = self.base_strategy.predict_allocation(
            train_eng, row_idx, recent_returns, risk_free_rate
        )
        
        # Estimate Kelly fraction
        kelly = self.estimate_kelly()
        
        # Apply Kelly scaling
        kelly_allocation = base_allocation * kelly
        
        # Update history (will be updated after actual return is known)
        try:
            pred = self.predictor.predict_return(train_eng, row_idx)
            self.prediction_history.append(pred)
            if len(self.prediction_history) > 200:
                self.prediction_history.pop(0)
        except:
            pass
        
        return np.clip(kelly_allocation, 0.0, 2.0)


class VaRConstrainedStrategy:
    """
    Strategy with Value-at-Risk (VaR) constraints.
    Limits allocation based on estimated VaR.
    """
    
    def __init__(self, predictor, base_strategy, var_confidence=0.05, var_lookback=100):
        """
        Args:
            predictor: Model predictor
            base_strategy: Base strategy
            var_confidence: VaR confidence level (0.05 = 95% VaR)
            var_lookback: Lookback window for VaR estimation
        """
        self.predictor = predictor
        self.base_strategy = base_strategy
        self.var_confidence = var_confidence
        self.var_lookback = var_lookback
        self.return_history = []
        self.is_trained = True
    
    def estimate_var(self, recent_returns):
        """Estimate Value-at-Risk"""
        if len(recent_returns) < 20:
            return 0.05  # Default 5% VaR
        
        # Calculate VaR from recent returns
        var = np.percentile(recent_returns, self.var_confidence * 100)
        return abs(var)
    
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        """Predict allocation with VaR constraint"""
        # Get base allocation
        base_allocation = self.base_strategy.predict_allocation(
            train_eng, row_idx, recent_returns, risk_free_rate
        )
        
        # Estimate VaR
        if len(recent_returns) >= self.var_lookback:
            var = self.estimate_var(recent_returns.tail(self.var_lookback))
            
            # Reduce allocation if VaR is high
            # If VaR > 5%, scale down allocation
            if var > 0.05:
                var_scale = 0.05 / var
                base_allocation = base_allocation * var_scale
        
        return np.clip(base_allocation, 0.0, 2.0)


class MaxDrawdownStrategy:
    """
    Strategy with maximum drawdown protection.
    Reduces allocation when approaching maximum drawdown limit.
    """
    
    def __init__(self, predictor, base_strategy, max_drawdown_limit=0.20, drawdown_window=252):
        """
        Args:
            predictor: Model predictor
            base_strategy: Base strategy
            max_drawdown_limit: Maximum allowed drawdown (20%)
            drawdown_window: Window for calculating drawdown
        """
        self.predictor = predictor
        self.base_strategy = base_strategy
        self.max_drawdown_limit = max_drawdown_limit
        self.drawdown_window = drawdown_window
        self.peak_value = 1.0
        self.cumulative_returns = [1.0]
        self.is_trained = True
    
    def calculate_drawdown(self, recent_returns):
        """Calculate current drawdown from peak"""
        if len(recent_returns) == 0:
            return 0.0
        
        # Calculate cumulative returns
        cumulative = (1 + recent_returns).cumprod()
        current_value = cumulative.iloc[-1]
        
        # Update peak
        if current_value > self.peak_value:
            self.peak_value = current_value
        
        # Calculate drawdown
        drawdown = (self.peak_value - current_value) / self.peak_value
        return drawdown
    
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        """Predict allocation with drawdown protection"""
        # Get base allocation
        base_allocation = self.base_strategy.predict_allocation(
            train_eng, row_idx, recent_returns, risk_free_rate
        )
        
        # Calculate current drawdown
        drawdown = self.calculate_drawdown(recent_returns)
        
        # Reduce allocation if approaching drawdown limit
        if drawdown > self.max_drawdown_limit * 0.5:  # Start reducing at 50% of limit
            # Scale down proportionally
            reduction_factor = 1.0 - (drawdown - self.max_drawdown_limit * 0.5) / (self.max_drawdown_limit * 0.5)
            reduction_factor = max(0.3, reduction_factor)  # Don't reduce below 30%
            base_allocation = base_allocation * reduction_factor
        
        return np.clip(base_allocation, 0.0, 2.0)

