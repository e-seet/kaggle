
import numpy as np
import pandas as pd
from src.strategy import Strategy

class RegimeSwitchingStrategy(Strategy):
    """
    Strategy that adapts leverage based on HMM Regime States.
    - Base Predictor: Ensemble or Quant Model
    - Logic: Alloc = w * RegimeMultiplier[State]
    """
    def __init__(self, predictor, regime_multipliers, max_leverage=2.0):
        """
        predictor: Base predictor/strategy (duck typed)
        regime_multipliers: dict mapping state (int) -> multiplier (float)
                            e.g. {0: 1.5, 1: 1.0, 2: 0.2}
        """
        self.predictor = predictor
        self.regime_multipliers = regime_multipliers
        self.max_leverage = max_leverage
        
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        # 1. Get Base Allocation (e.g. from Quant Strategy)
        if hasattr(self.predictor, 'predict_allocation'):
            # It's a Strategy
            w = self.predictor.predict_allocation(train_eng, row_idx, recent_returns, risk_free_rate)
        else:
            # It's a Predictor (Raw Alpha)
            w = self.predictor.predict_return(train_eng, row_idx)
            
        # 2. Get Regime
        # Check if 'hmm_state' exists. It should be an integer 0, 1, 2...
        if 'hmm_state' in train_eng.columns:
            state = int(train_eng.loc[row_idx, 'hmm_state'])
            
            # Apply Multiplier
            mult = self.regime_multipliers.get(state, 1.0)
            w *= mult
            
            # Optional: Dynamic HMM Logic override?
            # e.g. If State Probability is low confidence?
            # props = [train_eng.loc[row_idx, f'hmm_prob_state_{i}'] for i in range(3)]
            # For now, stick to hard switching.
            
        return np.clip(w, 0.0, self.max_leverage)
