
import pandas as pd
import numpy as np
import pickle
import sys
import os
import warnings
warnings.filterwarnings('ignore')

from src.features import AdvancedFeatureEngineer
from src.stochastic_features import StochasticFeatureEngineer
from src.utils import score_strategy, backtest_strategy

# Unpickling helpers
from src.strategy_regime import RegimeSwitchingStrategy
# Need all imports for pickling context
from src.strategy import AdvancedStrategy
from src.strategy_direct import DirectStrategy
from src.ensembles import StackedEnsemblePredictor
from src.models import AdvancedPredictor, XGBoostPredictorFixed
from src.models_sharpe import SharpeXGBoostPredictor
from src.strategy_quant import QuantVolatilityTargetingStrategy
from optimize_ensemble import EnsembleStrategy
from run_contextual_ensemble import ContextualEnsembleStrategyValid

class StrategyAsPredictor:
    def __init__(self, strategy):
        self.strategy = strategy
    def predict_return(self, train_eng, row_idx):
        if row_idx < 20: 
            recent = pd.Series([0])
        else:
            recent = train_eng.loc[row_idx-20:row_idx, 'forward_returns']
        return self.strategy.predict_allocation(train_eng, row_idx, recent)

def generate_submission(model, filename, train_eng):
    print(f"\nGenerating submission for {filename}...")
    # submission format: date_id, time_id, target
    # We need to predict for ALL rows? Or just valid ones?
    # Competition usually expects full test set. Here we use train_eng as proxy for "test".
    # We will simulate "production" loop over the whole dataset.
    
    # We'll use the indices that have targets for validation, 
    # but for "submission" file we usually just want the format.
    # In this local environment, we overwrite 'submission.csv'.
    
    # Let's generate for the range [1000:] used in validation
    # OR if this were real test, all rows.
    # User just wants the csv.
    
    # Let's run backtest to get allocations
    bt = backtest_strategy(train_eng, model, start_idx=1000)
    
    # Fill missing with 0?
    allocs = bt['allocation']
    
    # Create DF
    if 'time_id' in train_eng.columns:
        t_id = train_eng.loc[bt.index, 'time_id']
    else:
        t_id = 0
        
    sub = pd.DataFrame({
        'date_id': train_eng.loc[bt.index, 'date_id'],
        'time_id': t_id,
        'target': allocs
    })
    
    sub.to_csv(filename, index=False)
    print(f"Saved {filename}")

def main():
    print("Loading Data...")
    train_df = pd.read_csv('train.csv')
    fe = AdvancedFeatureEngineer()
    train_eng = fe.engineer_features(train_df)
    sfe = StochasticFeatureEngineer(verbose=False)
    train_eng = sfe.engineer_features(train_eng)

    # 1. Load HMM (Current Best)
    print("\nLoading HMM Strategy (hmm_17_strategy.pkl)...")
    with open('hmm_17_strategy.pkl', 'rb') as f:
        hmm_strat = pickle.load(f)
    
    score, metrics = score_strategy(train_eng, hmm_strat, start_idx=1000, verbose=False)
    print(f"HMM Score: {score}")
    generate_submission(hmm_strat, 'submission_hmm_873.csv', train_eng)

    # 2. Load Old Best (9.xx?)
    print("\nLoading Old Strategy (high_score_strategy.pkl)...")
    if os.path.exists('high_score_strategy.pkl'):
        with open('high_score_strategy.pkl', 'rb') as f:
            old_strat = pickle.load(f)
        
        score_old, metrics_old = score_strategy(train_eng, old_strat, start_idx=1000, verbose=False)
        print(f"Old Strategy Score: {score_old}")
        generate_submission(old_strat, 'submission_high_score.csv', train_eng)
    else:
        print("high_score_strategy.pkl not found!")

if __name__ == '__main__':
    main()
