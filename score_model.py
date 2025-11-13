"""
Reusable scoring module for competition models

Usage:
    from score_model import score_strategy
    
    score, metrics = score_strategy(train_eng, strategy, start_idx=1000)
    print(f"Competition Score: {score:.6f}")
"""

import pandas as pd
import numpy as np
from evaluation import score


def backtest_strategy(train_eng, strategy, start_idx=1000):
    """
    Backtest a strategy and return results
    
    Args:
        train_eng: DataFrame with engineered features
        strategy: Strategy object with predict_allocation method
        start_idx: Starting index for backtest
    
    Returns:
        DataFrame with backtest results
    """
    results = []
    
    for i in range(start_idx, len(train_eng)):
        # Get recent returns
        if i >= start_idx:
            recent_returns = train_eng.loc[start_idx:i, 'forward_returns']
        else:
            recent_returns = train_eng.loc[:i, 'forward_returns']
        
        # Get risk-free rate
        risk_free = train_eng.loc[i, 'risk_free_rate']
        if pd.isna(risk_free):
            risk_free = 0.0
        
        # Predict allocation
        try:
            allocation = strategy.predict_allocation(
                train_eng, i, recent_returns, risk_free
            )
        except:
            allocation = 1.0
        
        # Get actual return
        actual_return = train_eng.loc[i, 'forward_returns']
        
        # Calculate strategy return (competition formula)
        if not np.isnan(actual_return):
            strategy_return = risk_free * (1 - allocation) + allocation * actual_return
        else:
            strategy_return = np.nan
        
        results.append({
            'date_id': train_eng.loc[i, 'date_id'],
            'allocation': allocation,
            'strategy_return': strategy_return,
            'market_return': actual_return,
            'risk_free_rate': risk_free
        })
    
    return pd.DataFrame(results)


def score_strategy(train_eng, strategy, start_idx=1000, verbose=True):
    """
    Score a strategy using the competition metric
    
    Args:
        train_eng: DataFrame with engineered features
        strategy: Strategy object with predict_allocation method
        start_idx: Starting index for backtest
        verbose: Whether to print detailed results
    
    Returns:
        tuple: (competition_score, metrics_dict)
            - competition_score: float, the competition score
            - metrics_dict: dict with detailed performance metrics
    """
    if verbose:
        print("=" * 70)
        print("SCORING STRATEGY")
        print("=" * 70)
        print("Running backtest...")
    
    # Run backtest
    bt_results = backtest_strategy(train_eng, strategy, start_idx=start_idx)
    
    # Get valid results
    valid = bt_results.dropna(subset=['strategy_return', 'market_return', 'risk_free_rate'])
    
    if len(valid) < 50:
        if verbose:
            print(f"⚠️  ERROR: Not enough data for evaluation")
            print(f"   Need at least 50 valid predictions, got {len(valid)}")
        return None, None
    
    # Prepare data for evaluation.py
    solution = pd.DataFrame({
        'forward_returns': valid['market_return'].values,
        'risk_free_rate': valid['risk_free_rate'].values,
    })
    submission = pd.DataFrame({
        'prediction': valid['allocation'].values
    })
    
    # Calculate competition score
    competition_score = score(solution, submission, 'date_id')
    
    # Calculate additional metrics
    strategy_returns = valid['strategy_return']
    market_returns = valid['market_return']
    
    strategy_cum = (1 + strategy_returns).cumprod().iloc[-1] - 1
    market_cum = (1 + market_returns).cumprod().iloc[-1] - 1
    
    strategy_vol = strategy_returns.std() * np.sqrt(252)
    market_vol = market_returns.std() * np.sqrt(252)
    vol_ratio = strategy_vol / market_vol if market_vol > 0 else 0
    
    # Calculate Sharpe
    strategy_excess = strategy_returns - valid['risk_free_rate']
    strategy_cum_excess = (1 + strategy_excess).prod()
    strategy_mean_excess = (strategy_cum_excess) ** (1 / len(strategy_excess)) - 1
    sharpe = strategy_mean_excess / strategy_returns.std() * np.sqrt(252) if strategy_returns.std() > 0 else 0
    
    metrics = {
        'competition_score': competition_score,
        'strategy_cumulative_return': strategy_cum,
        'market_cumulative_return': market_cum,
        'outperformance': strategy_cum - market_cum,
        'strategy_sharpe': sharpe,
        'strategy_volatility': strategy_vol,
        'market_volatility': market_vol,
        'volatility_ratio': vol_ratio,
        'mean_allocation': valid['allocation'].mean(),
        'min_allocation': valid['allocation'].min(),
        'max_allocation': valid['allocation'].max(),
        'n_predictions': len(valid)
    }
    
    if verbose:
        print(f"✅ Backtest complete: {len(valid)} valid predictions\n")
        print("=" * 70)
        print("🏆 COMPETITION SCORE (Official Metric)")
        print("=" * 70)
        print(f"\n   Score: {competition_score:.6f}")
        print(f"   (This is what Kaggle uses to rank submissions)")
        
        print("\n" + "=" * 70)
        print("PERFORMANCE METRICS")
        print("=" * 70)
        print(f"   Strategy Cumulative Return: {strategy_cum:.2%}")
        print(f"   Market Cumulative Return:   {market_cum:.2%}")
        print(f"   Outperformance:             {strategy_cum - market_cum:.2%}")
        print(f"   Strategy Sharpe Ratio:     {sharpe:.3f}")
        print(f"   Strategy Volatility:       {strategy_vol:.2%}")
        print(f"   Market Volatility:         {market_vol:.2%}")
        print(f"   Volatility Ratio:          {vol_ratio:.3f}")
        print(f"   Mean Allocation:           {valid['allocation'].mean():.3f}")
        print(f"   Allocation Range:         [{valid['allocation'].min():.3f}, {valid['allocation'].max():.3f}]")
        
        print("\n" + "=" * 70)
        print("SCORE INTERPRETATION")
        print("=" * 70)
        
        if competition_score > 10.0:
            print("🎉🎉🎉 EXCEPTIONAL! Score > 10.0 - Top tier!")
        elif competition_score > 5.0:
            print("🎉🎉 EXCELLENT! Score > 5.0 - Very competitive!")
        elif competition_score > 1.0:
            print("🎉 GREAT! Score > 1.0 - Competitive!")
        elif competition_score > 0.5:
            print("✅ GOOD! Score > 0.5 - Much better than baseline!")
        elif competition_score > 0.1:
            print("⚠️  DECENT - Score > 0.1 - Better than simple strategies")
        else:
            print("❌ LOW - Score < 0.1 - Needs improvement")
        
        if vol_ratio > 1.20:
            print(f"\n⚠️  WARNING: Volatility ratio ({vol_ratio:.3f}) > 1.20 - Penalty applied!")
        else:
            print(f"\n✅ Volatility constraint satisfied (ratio = {vol_ratio:.3f} ≤ 1.20)")
        
        if strategy_cum > market_cum:
            print(f"✅ Beating market by {strategy_cum - market_cum:.2%}")
        else:
            print(f"❌ Underperforming market by {market_cum - strategy_cum:.2%}")
        
        print(f"\n💡 Gap to top scores (13+): {13.0 - competition_score:.6f}")
        print("=" * 70)
    
    return competition_score, metrics


def quick_score(train_eng, strategy, start_idx=1000):
    """
    Quick scoring - just returns the score without verbose output
    
    Usage:
        score = quick_score(train_eng, my_strategy)
        print(f"Score: {score}")
    """
    score_val, _ = score_strategy(train_eng, strategy, start_idx=start_idx, verbose=False)
    return score_val


if __name__ == "__main__":
    print("✅ score_model.py loaded!")
    print("\nUsage:")
    print("  from score_model import score_strategy, quick_score")
    print("  ")
    print("  # Full scoring with details")
    print("  score, metrics = score_strategy(train_eng, my_strategy)")
    print("  ")
    print("  # Quick score only")
    print("  score = quick_score(train_eng, my_strategy)")

