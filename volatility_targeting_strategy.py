"""
Volatility Targeting Strategy for Market Prediction

Implements dynamic volatility targeting to maintain portfolio volatility
within competition constraints (≤120% of market volatility).
"""

import numpy as np
import pandas as pd


class VolatilityTargetingStrategy:
    """
    Strategy that explicitly targets a specific volatility ratio relative to market.
    Uses dynamic position sizing based on realized volatility.
    """
    
    def __init__(self, predictor, target_vol_ratio=1.15, max_allocation=2.0,
                 scaling_factor=30.0, vol_window=20, vol_lookback=60):
        """
        Args:
            predictor: Model that predicts expected returns
            target_vol_ratio: Target volatility ratio vs market (default: 1.15 = 115%)
            max_allocation: Maximum allocation (default: 2.0 = 200% leverage)
            scaling_factor: Base scaling for return-to-allocation conversion
            vol_window: Window for calculating recent volatility
            vol_lookback: Lookback period for volatility estimation
        """
        self.predictor = predictor
        self.target_vol_ratio = target_vol_ratio
        self.max_allocation = max_allocation
        self.scaling_factor = scaling_factor
        self.vol_window = vol_window
        self.vol_lookback = vol_lookback
        
        # Track recent allocations for volatility estimation
        self.allocation_history = []
        self.return_history = []
    
    def estimate_strategy_volatility(self, recent_returns, recent_allocations):
        """
        Estimate strategy volatility based on recent allocations and returns.
        
        Args:
            recent_returns: Series of recent market returns
            recent_allocations: Series of recent allocations
            
        Returns:
            Estimated annualized strategy volatility
        """
        if len(recent_returns) < self.vol_window or len(recent_allocations) < self.vol_window:
            return None
        
        # Calculate strategy returns
        strategy_returns = []
        for i in range(len(recent_returns)):
            if i < len(recent_allocations):
                # Simplified: allocation * market_return
                # In practice, would need risk-free rate
                strategy_returns.append(recent_allocations.iloc[i] * recent_returns.iloc[i])
        
        if len(strategy_returns) < self.vol_window:
            return None
        
        strategy_returns_series = pd.Series(strategy_returns)
        vol = strategy_returns_series.tail(self.vol_window).std() * np.sqrt(252)
        return vol
    
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        """
        Predict allocation with explicit volatility targeting.
        
        Args:
            train_eng: DataFrame with engineered features
            row_idx: Current row index
            recent_returns: Series of recent market returns
            risk_free_rate: Current risk-free rate
            
        Returns:
            Allocation value between 0 and max_allocation
        """
        # Predict expected return
        expected_return = self.predictor.predict_return(train_eng, row_idx)
        
        # Convert to base allocation
        excess_return = expected_return - risk_free_rate
        base_allocation = 1.0 + excess_return * self.scaling_factor
        
        # Volatility targeting
        if len(recent_returns) >= self.vol_lookback:
            # Calculate market volatility
            market_vol = recent_returns.tail(self.vol_lookback).std() * np.sqrt(252)
            
            if market_vol > 0:
                # Target volatility
                target_vol = self.target_vol_ratio * market_vol
                
                # Estimate current strategy volatility if we have history
                if len(self.allocation_history) >= self.vol_window:
                    recent_alloc_series = pd.Series(self.allocation_history[-self.vol_window:])
                    recent_ret_series = recent_returns.tail(self.vol_window)
                    
                    estimated_vol = self.estimate_strategy_volatility(recent_ret_series, recent_alloc_series)
                    
                    if estimated_vol is not None and estimated_vol > 0:
                        # Scale allocation to target volatility
                        vol_scale = target_vol / estimated_vol
                        base_allocation = base_allocation * vol_scale
                
                # Alternative: Use simple volatility scaling
                # If base_allocation would lead to high vol, scale it down
                estimated_vol_simple = abs(base_allocation) * market_vol
                if estimated_vol_simple > target_vol:
                    vol_scale_simple = target_vol / estimated_vol_simple
                    base_allocation = base_allocation * vol_scale_simple
                
                # Hard cap based on volatility constraint
                max_alloc_by_vol = self.target_vol_ratio * 1.1  # 10% buffer
                base_allocation = np.clip(base_allocation, -max_alloc_by_vol, max_alloc_by_vol)
        
        # Final bounds
        allocation = np.clip(base_allocation, 0.0, self.max_allocation)
        
        # Update history
        self.allocation_history.append(allocation)
        if len(self.allocation_history) > self.vol_lookback:
            self.allocation_history.pop(0)
        
        if len(recent_returns) > 0:
            self.return_history.append(recent_returns.iloc[-1])
            if len(self.return_history) > self.vol_lookback:
                self.return_history.pop(0)
        
        return allocation


class DynamicScalingStrategy:
    """
    Strategy with dynamic scaling_factor based on volatility regime.
    More aggressive in low vol, more conservative in high vol.
    """
    
    def __init__(self, predictor, base_scaling=30.0, target_vol_ratio=1.18,
                 max_allocation=2.0, vol_window=20):
        self.predictor = predictor
        self.base_scaling = base_scaling
        self.target_vol_ratio = target_vol_ratio
        self.max_allocation = max_allocation
        self.vol_window = vol_window
    
    def get_volatility_regime(self, recent_returns):
        """Classify current volatility regime"""
        if len(recent_returns) < self.vol_window:
            return 'normal'
        
        market_vol = recent_returns.tail(self.vol_window).std() * np.sqrt(252)
        vol_median = recent_returns.tail(252).std() * np.sqrt(252) if len(recent_returns) >= 252 else market_vol
        
        if market_vol > vol_median * 1.5:
            return 'high'
        elif market_vol < vol_median * 0.7:
            return 'low'
        else:
            return 'normal'
    
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        """Predict allocation with dynamic scaling"""
        # Get volatility regime
        regime = self.get_volatility_regime(recent_returns)
        
        # Adjust scaling based on regime
        if regime == 'low':
            scaling = self.base_scaling * 1.3  # More aggressive in low vol
        elif regime == 'high':
            scaling = self.base_scaling * 0.7  # More conservative in high vol
        else:
            scaling = self.base_scaling
        
        # Predict return
        expected_return = self.predictor.predict_return(train_eng, row_idx)
        
        # Convert to allocation
        excess_return = expected_return - risk_free_rate
        base_allocation = 1.0 + excess_return * scaling
        
        # Volatility control
        if len(recent_returns) >= self.vol_window:
            market_vol = recent_returns.tail(self.vol_window).std() * np.sqrt(252)
            if market_vol > 0:
                estimated_vol = abs(base_allocation) * market_vol
                target_vol = self.target_vol_ratio * market_vol
                
                if estimated_vol > target_vol:
                    scale_factor = target_vol / estimated_vol
                    base_allocation = base_allocation * scale_factor
                
                max_alloc = self.target_vol_ratio * 1.05
                base_allocation = np.clip(base_allocation, -max_alloc, max_alloc)
        
        return np.clip(base_allocation, 0.0, self.max_allocation)


class DrawdownProtectionStrategy:
    """
    Strategy with drawdown protection - reduces allocation during drawdowns.
    """
    
    def __init__(self, predictor, base_strategy, max_drawdown_threshold=0.15,
                 drawdown_reduction=0.5):
        """
        Args:
            predictor: Model predictor
            base_strategy: Base strategy to use (e.g., AdvancedStrategy)
            max_drawdown_threshold: Drawdown threshold to trigger protection (15%)
            drawdown_reduction: Reduction factor when in drawdown (0.5 = 50% allocation)
        """
        self.predictor = predictor
        self.base_strategy = base_strategy
        self.max_drawdown_threshold = max_drawdown_threshold
        self.drawdown_reduction = drawdown_reduction
        self.peak_value = 1.0
        self.cumulative_returns = [1.0]
    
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
        
        # Calculate drawdown
        drawdown = self.calculate_drawdown(recent_returns)
        
        # Reduce allocation if in drawdown
        if drawdown > self.max_drawdown_threshold:
            # Scale down allocation proportionally to drawdown severity
            reduction_factor = 1.0 - (drawdown - self.max_drawdown_threshold) / (1.0 - self.max_drawdown_threshold)
            reduction_factor = max(self.drawdown_reduction, reduction_factor)
            base_allocation = base_allocation * reduction_factor
        
        return np.clip(base_allocation, 0.0, 2.0)

