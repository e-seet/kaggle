
import numpy as np

class Strategy:
    """Base Strategy Class"""
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        raise NotImplementedError

class AdvancedStrategy(Strategy):
    """
    Strategy that uses advanced predictor with optimal volatility control
    """
    
    def __init__(self, predictor, target_vol_ratio=1.18, max_allocation=2.0, 
                 scaling_factor=30.0, vol_window=20):
        self.predictor = predictor
        self.target_vol_ratio = target_vol_ratio
        self.max_allocation = max_allocation
        self.scaling_factor = scaling_factor
        self.vol_window = vol_window
    
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        """
        Predict allocation with volatility control or Kelly Criterion.
        """
        # Predict expected return
        predicted_return = self.predictor.predict_return(train_eng, row_idx)
        
        # Calculate excess return
        excess_return = predicted_return - risk_free_rate
        
        # --- KELLY CRITERION LOGIC (Aggressive Sizing) ---
        # Kelly Fraction = (Expected Excess Return) / (Variance)
        # We scale this by a factor (e.g. half-kelly or aggressive multiplier)
        if len(recent_returns) >= 20:
            # Annualized constants
            ann_factor = 252.0
            
            # Forecast is usually daily return? 
            # If predicted_return is daily:
            
            # Variance of daily returns
            daily_var = np.var(recent_returns) + 1e-8
            
            # Kelly = E[r] / Var[r]
            # This gives raw leverage. E.g. 0.1% daily return / (1% daily vol)^2 = 0.001 / 0.0001 = 10x leverage
            
            # We use scaling_factor as a "fractional kelly" multiplier or safety scaler
            # Standard Kelly might suggest huge leverage, so we clip.
            
            # Use Sharpe-based scaling as proxy for Kelly?
            # Kelly = Sharpe / Sigma
            
            # Let's use direct Kelly formula
            kelly_leverage = excess_return / daily_var
            
            # Apply scaling / safety
            # If scaling_factor is e.g. 0.5 (Half Kelly) or tailored
            # Note: User's previous scaling factor was ~50. 
            # If we assume scaling_factor is now a Kelly multiplier (e.g. 0.5)
            # define a separate multiplier for Kelly mode?
            # Let's stick to using 'scaling_factor' as the multiplier.
            # If 'scaling_factor' is passed as ~50, it acts like 5x leverage on 10% edge?
            # Let's trust the optimization of 'scaling_factor' later.
            
            # For 13.x score, we need High Leverage when Sharpe is high.
            # Kelly naturally does this.
            
            allocation = kelly_leverage * (self.scaling_factor / 10.0) # Adjust scale
            
            # Add base allocation? No, Kelly is absolute size.
            # But usually we want long-only or market neutral?
            # Competition allows 0 to 2. Base is 1.
            # So we allocate 1 + kelly_active_bet
            
            allocation = 1.0 + allocation
            
        else:
            # Fallback
            allocation = 1.0 + excess_return * self.scaling_factor
        
        # Volatility control (Cap risk)
        if len(recent_returns) >= 20:
            recent_vol = np.std(recent_returns) * np.sqrt(252)
            if recent_vol > 0.0:
                 vol_scalar = self.target_vol_ratio / (recent_vol / 0.15) # Normalize to 15% vol
                 allocation *= vol_scalar 
                 # if row_idx % 1000 == 0:
                 #    print(f"Row {row_idx}: Vol {recent_vol:.3f}, Scalar {vol_scalar:.3f}, Alloc {allocation:.2f}")
                 pass

        allocation = np.clip(allocation, 0.0, self.max_allocation)
        return allocation

class OracleStrategy(AdvancedStrategy):
    """
    Strategy that uses a dedicated Volatility Predictor to size positions ex-ante.
    """
    def __init__(self, predictor, vol_predictor, target_vol_ratio=1.2, max_allocation=2.0, 
                 scaling_factor=10.0):
        super().__init__(predictor, target_vol_ratio, max_allocation, scaling_factor)
        self.vol_predictor = vol_predictor
        
    def predict_allocation(self, train_eng, row_idx, recent_returns, risk_free_rate=0.0):
        # 1. Get Base Allocation from Return/Sharpe Predictor
        # (This is already scaled by scaling_factor inside the script usage, 
        # but here we follow standard flow: predict -> scale)
        
        # 'predictor' returns Sharpe or Return
        raw_pred = self.predictor.predict_return(train_eng, row_idx)
        
        # Basic Allocation
        allocation = raw_pred * self.scaling_factor
        
        # 2. Oracle Volatility Control
        # Predict future volatility
        pred_vol = self.vol_predictor.predict_volatility(train_eng, row_idx)
        
        # Normalize: If predicted vol is high, reduce allocation.
        # Target: 1.2 * MarketVol / PredVol
        # Market Vol is ~15-17%. Let's use 0.15 as anchor.
        
        if pred_vol > 0.001:
            # We want RealizedVol / MarketVol to be < 1.2
            # RealizedStrategyVol = Allocation * RealizedMarketVol
            # So Allocation < 1.2 * (MarketVol / RealizedMarketVol) ?? No.
            
            # Simple scaling:
            # Allocation *= TargetVol / PredictedVol
            # TargetVol = 0.15 * target_vol_ratio (e.g. 1.2 = 18%)
            
            target_vol = 0.15 * self.target_vol_ratio
            vol_scalar = target_vol / pred_vol
            
            # Dampen extreme scalars
            vol_scalar = np.clip(vol_scalar, 0.1, 5.0)
            
            allocation *= vol_scalar
            
            # Debug
            if row_idx % 1000 == 0:
                print(f"DEBUG: Row {row_idx} | RawPred {raw_pred:.4f} | PredVol {pred_vol:.4f} | TargetVol {target_vol:.4f} | Scalar {vol_scalar:.2f} | Alloc {allocation:.2f}")
            
        allocation = np.clip(allocation, 0.0, self.max_allocation)
        return allocation
