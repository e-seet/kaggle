
"""
Voting Ensemble Logic.
Averages allocation predictions from multiple strategies.
"""
import numpy as np

class VotingStrategy:
    """
    Ensemble that predicts the average allocation of multiple sub-strategies.
    """
    def __init__(self, strategies):
        self.strategies = strategies
        self.scaling_factor = 1.0 # Applied to the AVERAGE
        self.max_allocation = 2.0
        
    def predict_allocation(self, train_eng, i, recent_returns, risk_free):
        allocations = []
        for strat in self.strategies:
            try:
                # We need to ensure we use the sub-strategy's own logic, 
                # but we ignore their individual scaling/clipping for now? 
                # No, better to let them predict their "raw" allocation?
                # Most strategies in this codebase have scaling inside predict_allocation.
                # Ideally, we average the "raw signal" before scaling.
                # But AdvancedStrategy outputs final scaled allocation.
                
                # Let's assume strategies are trained predictors.
                # If they are AdvancedStrategy objects, they return final allocation.
                a = strat.predict_allocation(train_eng, i, recent_returns, risk_free)
                allocations.append(a)
            except:
                allocations.append(0.0)
        
        # Average
        avg_allocation = np.mean(allocations)
        
        # Apply Global Scaling (if needed, or just rely on sub-strategies)
        # If sub-strategies are already scaled to 0.5 leverage, then average is 0.5.
        # If we want to tune the ensemble leverage, we can apply an extra factor.
        # But let's keep it simple: Just average.
        
        # Optional: Additional scaling
        final = avg_allocation * self.scaling_factor
        
        # Clip
        if final > self.max_allocation: final = self.max_allocation
        if final < 0.0: final = 0.0 # Long only?
        # Competition specific: min 0, max 2
        return max(0.0, min(2.0, final))
