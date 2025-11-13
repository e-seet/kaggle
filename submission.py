"""
Kaggle Submission Script for Hull Tactical Market Prediction
Supports both Markov Chain and High-Score (ML-based) strategies

This script uses the kaggle_evaluation API to make predictions.
"""

import pickle
import numpy as np
import pandas as pd
from kaggle_evaluation import kaggle_competition

# Try to load high-score strategy first, fallback to Markov
print("Loading models...")
strategy = None
mc_model = None

try:
    with open('high_score_strategy.pkl', 'rb') as f:
        strategy = pickle.load(f)
    print("✅ Loaded HighScoreStrategy (ML-based)")
except:
    try:
        with open('betting_strategy.pkl', 'rb') as f:
            strategy = pickle.load(f)
        print("✅ Loaded betting strategy")
    except:
        pass

try:
    with open('markov_model.pkl', 'rb') as f:
        mc_model = pickle.load(f)
    print("✅ Loaded Markov model")
except:
    pass

if strategy is None:
    raise FileNotFoundError("No strategy found! Train a model first.")

print("Models loaded successfully!")

# Track recent returns for volatility calculation
recent_returns_history = []


def predict_allocation(row, train_df=None):
    """
    Predict allocation for a single row.
    Works with both HighScoreStrategy and simple strategies.
    
    Args:
        row: A row from the test data
        train_df: Full training dataframe (for HighScoreStrategy)
        
    Returns:
        Allocation value between 0 and 2
    """
    global recent_returns_history
    
    # Get risk-free rate
    risk_free = row.get('lagged_risk_free_rate', 0.0)
    if pd.isna(risk_free):
        risk_free = 0.0
    
    # Get lagged return for recent returns history
    lagged_return = row.get('lagged_forward_returns', np.nan)
    if not pd.isna(lagged_return):
        recent_returns_history.append(lagged_return)
        if len(recent_returns_history) > 100:
            recent_returns_history.pop(0)
    
    recent_returns = pd.Series(recent_returns_history)
    
    # Check if this is HighScoreStrategy
    if hasattr(strategy, 'predict_allocation') and 'train_df' in str(strategy.predict_allocation.__code__.co_varnames):
        # HighScoreStrategy - needs train_df
        if train_df is not None:
            try:
                # Use row index if available, otherwise use last index
                row_idx = getattr(row, 'name', len(train_df) - 1)
                allocation = strategy.predict_allocation(
                    train_df, row_idx, recent_returns, risk_free
                )
                return allocation
            except:
                pass
    
    # Simple strategy or fallback
    if hasattr(strategy, 'predict_allocation'):
        try:
            allocation = strategy.predict_allocation(recent_returns, risk_free)
            return allocation
        except:
            pass
    
    # Fallback: use Markov chain if available
    if mc_model is not None:
        lagged_excess = row.get('lagged_market_forward_excess_returns', np.nan)
        if not pd.isna(lagged_excess):
            current_state = mc_model.get_current_state(lagged_excess)
            expected_return = mc_model.predict_expected_return(current_state)
            # Simple allocation
            excess = expected_return - risk_free
            allocation = 1.0 + excess * 20.0
            return np.clip(allocation, 0.0, 2.0)
    
    # Ultimate fallback
    return 1.0


def make_submission():
    """Main submission function using the Kaggle evaluation API"""
    print("\nStarting submission process...")
    
    # Load training data for HighScoreStrategy
    train_df = None
    if hasattr(strategy, 'predict_allocation') and 'train_df' in str(strategy.predict_allocation.__code__.co_varnames):
        try:
            train_df = pd.read_csv('train.csv')
            print("✅ Loaded training data for feature-based strategy")
        except:
            print("⚠️  Could not load training data")
    
    with kaggle_competition('hull-tactical-market-prediction') as competition:
        # Iterate through test data
        for row in competition.iter_test():
            # Make prediction
            allocation = predict_allocation(row, train_df)
            
            # Ensure allocation is within bounds [0, 2]
            allocation = np.clip(allocation, 0.0, 2.0)
            
            # Submit prediction
            competition.predict(allocation=allocation)
            
            if hasattr(row, 'name') and row.name % 50 == 0:
                print(f"Processed row {row.name}, allocation: {allocation:.4f}")
    
    print("\nSubmission completed!")


if __name__ == "__main__":
    make_submission()

