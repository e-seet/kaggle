
import numpy as np

class DirectStrategy:
    """
    Strategy that takes direct weight predictions from a Sharpe-optimized model.
    No Kelly criterion, just direct allocation with volatility clipping.
    """
    
    def __init__(self, predictor, max_allocation=2.0, leverage_multiplier=1.0, 
                 target_vol=0.15, vol_window=20):
        self.predictor = predictor
        self.max_allocation = max_allocation
        self.leverage_multiplier = leverage_multiplier # Additional scaling if needed
        self.target_vol = target_vol
        self.vol_window = vol_window
    
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        """
        Get allocation directly from predictor and apply safety limits.
        """
        # 1. Get raw weight from model
        raw_weight = self.predictor.predict_return(train_eng, row_idx)
        
        # 2. Apply Multiplier (Global scaling)
        allocation = raw_weight * self.leverage_multiplier
        
        # 3. Volatility Safety Cap (Not scaling, just Cap)
        # If realized vol is EXTREME, we throttle.
        if len(recent_returns) >= self.vol_window:
            recent_vol = np.std(recent_returns) * np.sqrt(252)
            
            # If recent vol > 2x Target, start reducing
            # Safe limit: Don't trade if vol > 50%? Or just scale down.
            # Let's use a soft cap: If vol > 20%, scale down.
            
            if recent_vol > 0.20:
                scalar = 0.20 / recent_vol
                allocation *= scalar
                
        # 4. Hard Clip
        allocation = np.clip(allocation, -self.max_allocation, self.max_allocation)
        
        # The environment expects absolute allocation? Or signed?
        # Standard: Signed. Negative = Short.
        # But Hull competition usually is Long (0 to 2) or Long/Short?
        # The notebook shows allocations can be 0 to 2 in implementation, 
        # but User wants score. 
        # wait, `submission.py` usually sums `model_allocation`.
        # Kaggle Hull Tactical is usually Long Only (0 to 200%)?
        # Checking `run_ultra.py`: clip(0.0, max_allocation).
        # Ah, if it's Long Only, then Signed Weights are bad if they are negative.
        # But `market_forward_excess_returns` can be negative.
        # If model says "Short", we should go to 0.
        
        # Let's enforce Long Only for now (verify this!)
        # Check `fix_penalty.py` or default utils.
        # `score_strategy` in notebooks: usually clip(0, 2).
        
        # Let's enforce 0 floor.
        allocation = max(0.0, allocation)
        
        return allocation
