
import pandas as pd
import numpy as np
import pickle
import sys
import os
from src.features import AdvancedFeatureEngineer
from src.stochastic_features import StochasticFeatureEngineer
from src.strategy_regime import RegimeSwitchingStrategy
from src.utils import score_strategy
# StrategyAsPredictor helper (must define before unpickling)
class StrategyAsPredictor:
    def __init__(self, strategy):
        self.strategy = strategy
    def predict_return(self, train_eng, row_idx):
        if row_idx < 20: 
            recent = pd.Series([0])
        else:
            recent = train_eng.loc[row_idx-20:row_idx, 'forward_returns']
        return self.strategy.predict_allocation(train_eng, row_idx, recent)

# Dependencies for unpickling
from src.strategy import AdvancedStrategy
from src.strategy_direct import DirectStrategy
from src.ensembles import StackedEnsemblePredictor
from src.models import AdvancedPredictor, XGBoostPredictorFixed
from src.models_sharpe import SharpeXGBoostPredictor
from src.strategy_quant import QuantVolatilityTargetingStrategy
from optimize_ensemble import EnsembleStrategy
from run_contextual_ensemble import ContextualEnsembleStrategyValid

import warnings
warnings.filterwarnings('ignore')

print("Loading Data (inc. HMM)...")
train_df = pd.read_csv('train.csv')
fe = AdvancedFeatureEngineer()
train_eng = fe.engineer_features(train_df)

# IMPORTANT: Ensure HMM features are present. 
# StochasticFeatureEngineer adds them.
sfe = StochasticFeatureEngineer(verbose=True)
train_eng = sfe.engineer_features(train_eng)

print("\nAnalyzing HMM States...")
if 'hmm_state' not in train_eng.columns:
    print("Error: HMM State not found!")
    sys.exit(1)

# Group by State to understand broad properties on TRAIN set
stats = train_eng.groupby('hmm_state')[['forward_returns', 'realized_vol_20']].mean()
print("State Stats (Training):")
print(stats)

# Heuristic identification
# Low Vol + Positive Return -> Bull (Safe)
# High Vol + Negative Return -> Crash (Danger)
# High Vol + Positive Return -> Volatile Bull (Risky)

print("\nLoading Base Strategy (Quant)...")
if not os.path.exists('quant_17_strategy.pkl'):
    print("Quant strategy not found, using final_17...")
    target_pkl = 'final_17_strategy.pkl'
else:
    target_pkl = 'quant_17_strategy.pkl'

with open(target_pkl, 'rb') as f:
    base_strat = pickle.load(f)

print(f"Loaded {target_pkl}")

# Wrapping Base Strategy
# We want to optimize Multipliers [m0, m1, m2] for states 0, 1, 2.

# Grid Search
print("\nOptimizing Regime Multipliers...")
# State IDs are 0, 1, 2. We don't know which is which until runtime stats print.
# But we can try ranges.
# E.g. [0.5, 1.0, 1.5]

candidates = [
    {0: 1.0, 1: 1.0, 2: 1.0}, # Baseline
    {0: 1.5, 1: 1.0, 2: 0.5}, # Aggressive 0, Conservative 2
    {0: 0.5, 1: 1.0, 2: 1.5}, # Reverse
    {0: 1.2, 1: 0.8, 2: 0.2}, # De-risk
    {0: 1.5, 1: 1.2, 2: 0.8}, # Bullish
]

# Better: Interpret Stats first?
# We'll run a small loop to sort states by volatility.
# Let's assume the script prints stats, then we manually deduce and hardcode ranges? 
# No, let's auto-detect.

vol_means = train_eng.groupby('hmm_state')['realized_vol_20'].mean()
low_vol_state = vol_means.idxmin()
high_vol_state = vol_means.idxmax()
mid_vol_state = list(set([0,1,2]) - {low_vol_state, high_vol_state})[0]

print(f"Auto-Detected States based on Volatility:")
print(f"  Low Vol (Safe?): {low_vol_state}")
print(f"  Mid Vol:         {mid_vol_state}")
print(f"  High Vol (Risk): {high_vol_state}")

# Define multipliers relative to Volatility Regime
# We generally want to LEVERAGE Low Vol and DE-LEVERAGE High Vol (Volatility Targeting logic).
# But Strategy might already do that?
# The Quant Strategy ALREADY does volatility targeting.
# So HMM might be redundant or orthogonal (Regime vs Local Vol).
# HMM captures "State", Vol measures "Noise".
# Let's try to boost Low Vol state.

multipliers_list = [
    # (Low, Mid, High)
    (1.0, 1.0, 1.0),
    (1.2, 1.0, 0.8),
    (1.5, 1.0, 0.5),
    (1.5, 0.8, 0.2), # Crash protection
    (2.0, 1.0, 0.5), # Super aggressive in calm
    (1.2, 1.1, 1.0), # Mild
]

best_score = -999
best_mults = {}

print(f"\n{'Multipliers':<20} | {'Score':<10} | {'Sharpe':<10}")
print("-" * 50)

for m_low, m_mid, m_high in multipliers_list:
    current_map = {
        low_vol_state: m_low,
        mid_vol_state: m_mid,
        high_vol_state: m_high
    }
    
    rss = RegimeSwitchingStrategy(base_strat, current_map)
    
    # Score
    # Warning: Re-running feature eng every time? No, train_eng passed.
    score, metrics = score_strategy(train_eng, rss, start_idx=1000, verbose=False)
    
    m_str = f"{m_low},{m_mid},{m_high}"
    print(f"{m_str:<20} | {score:<10.4f} | {metrics['strategy_sharpe']:<10.3f}")
    
    if score > best_score:
        best_score = score
        best_mults = current_map

print("-" * 50)
print(f"Best Score: {best_score}")
print(f"Best Multipliers: {best_mults}")

# Save
best_rss = RegimeSwitchingStrategy(base_strat, best_mults)
with open('hmm_17_strategy.pkl', 'wb') as f:
    pickle.dump(best_rss, f)
print("Saved hmm_17_strategy.pkl")
