"""
Quick script to check the current model's performance
"""

import pickle
import pandas as pd
import numpy as np
from evaluation import score

# Load the saved strategy
print("=" * 70)
print("CHECKING SAVED MODEL PERFORMANCE")
print("=" * 70)

try:
    with open('high_score_strategy.pkl', 'rb') as f:
        strategy = pickle.load(f)
    print("✅ Loaded: high_score_strategy.pkl")
except:
    try:
        with open('betting_strategy.pkl', 'rb') as f:
            strategy = pickle.load(f)
        print("✅ Loaded: betting_strategy.pkl")
    except:
        print("❌ No strategy found!")
        exit(1)

# Load training data
train_df = pd.read_csv('train.csv')
print(f"✅ Loaded training data: {len(train_df)} rows")

# Backtest function (simplified)
def quick_backtest(train_df, strategy, start_idx=1000):
    """Quick backtest to get score"""
    results = []
    
    for i in range(start_idx, len(train_df)):
        # Get recent returns
        if i >= start_idx:
            recent_returns = train_df.loc[start_idx:i, 'forward_returns']
        else:
            recent_returns = train_df.loc[:i, 'forward_returns']
        
        risk_free = train_df.loc[i, 'risk_free_rate']
        if pd.isna(risk_free):
            risk_free = 0.0
        
        # Predict allocation
        try:
            if hasattr(strategy, 'predict_allocation'):
                # Check if it needs train_df
                import inspect
                sig = inspect.signature(strategy.predict_allocation)
                if 'train_df' in sig.parameters:
                    allocation = strategy.predict_allocation(train_df, i, recent_returns, risk_free)
                else:
                    allocation = strategy.predict_allocation(recent_returns, risk_free)
            else:
                allocation = 1.0
        except:
            allocation = 1.0
        
        actual_return = train_df.loc[i, 'forward_returns']
        
        if not np.isnan(actual_return):
            strategy_return = risk_free * (1 - allocation) + allocation * actual_return
        else:
            strategy_return = np.nan
        
        results.append({
            'allocation': allocation,
            'strategy_return': strategy_return,
            'market_return': actual_return,
            'risk_free_rate': risk_free
        })
    
    return pd.DataFrame(results)

# Run backtest
print("\nRunning backtest...")
bt_results = quick_backtest(train_df, strategy, start_idx=1000)

# Calculate score
valid = bt_results.dropna(subset=['strategy_return', 'market_return', 'risk_free_rate'])

if len(valid) >= 50:
    solution = pd.DataFrame({
        'forward_returns': valid['market_return'].values,
        'risk_free_rate': valid['risk_free_rate'].values,
    })
    submission = pd.DataFrame({
        'prediction': valid['allocation'].values
    })
    
    competition_score = score(solution, submission, 'date_id')
    
    # Calculate basic metrics
    strategy_returns = valid['strategy_return']
    market_returns = valid['market_return']
    
    strategy_cum = (1 + strategy_returns).cumprod().iloc[-1] - 1
    market_cum = (1 + market_returns).cumprod().iloc[-1] - 1
    
    strategy_vol = strategy_returns.std() * np.sqrt(252)
    market_vol = market_returns.std() * np.sqrt(252)
    vol_ratio = strategy_vol / market_vol if market_vol > 0 else 0
    
    print("\n" + "=" * 70)
    print("CURRENT MODEL RESULTS")
    print("=" * 70)
    print(f"\n🏆 Competition Score: {competition_score:.6f}")
    print(f"\nPerformance Metrics:")
    print(f"   Strategy Cumulative Return: {strategy_cum:.2%}")
    print(f"   Market Cumulative Return:   {market_cum:.2%}")
    print(f"   Outperformance:             {strategy_cum - market_cum:.2%}")
    print(f"   Strategy Volatility:        {strategy_vol:.2%}")
    print(f"   Market Volatility:          {market_vol:.2%}")
    print(f"   Volatility Ratio:           {vol_ratio:.3f}")
    print(f"   Mean Allocation:            {valid['allocation'].mean():.3f}")
    print(f"   Allocation Range:           [{valid['allocation'].min():.3f}, {valid['allocation'].max():.3f}]")
    
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    
    if competition_score > 5.0:
        print("🎉🎉🎉 EXCEPTIONAL! Score > 5.0 - Top tier performance!")
    elif competition_score > 1.0:
        print("🎉 EXCELLENT! Score > 1.0 - Very competitive!")
    elif competition_score > 0.5:
        print("✅ GOOD! Score > 0.5 - Much better than baseline!")
    elif competition_score > 0.1:
        print("⚠️  DECENT - Score > 0.1 - Better than simple strategies")
    else:
        print("❌ LOW - Score < 0.1 - Needs improvement")
    
    if vol_ratio > 1.20:
        print(f"⚠️  WARNING: Volatility ratio ({vol_ratio:.3f}) exceeds 1.20 limit!")
        print("   This will cause a penalty. Consider reducing allocation scaling.")
    elif vol_ratio <= 1.20:
        print(f"✅ Volatility constraint satisfied (ratio = {vol_ratio:.3f} ≤ 1.20)")
    
    if strategy_cum > market_cum:
        print(f"✅ Beating market by {strategy_cum - market_cum:.2%}")
    else:
        print(f"❌ Underperforming market by {market_cum - strategy_cum:.2%}")
        print("   This will cause a return penalty.")
    
    print("\n" + "=" * 70)
    print("COMPARISON TO TARGET")
    print("=" * 70)
    print(f"Your Score:     {competition_score:.6f}")
    print(f"Top Scores:     13+")
    print(f"Gap:            {13.0 - competition_score:.6f}")
    
    if competition_score < 1.0:
        print("\n💡 To reach top scores (13+), you likely need:")
        print("   1. Better feature engineering")
        print("   2. More sophisticated models (XGBoost, Neural Networks)")
        print("   3. Ensemble of multiple strong models")
        print("   4. Advanced feature selection and interaction terms")
    
else:
    print("⚠️  Not enough valid data for evaluation")

