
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
    
    print(f"Backtesting from index {start_idx} to {len(train_eng)}...")
    
    # Pre-fetch columns to avoid repetitive DataFrame access overhead if possible,
    # but strategy needs full DF usually.
    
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
        except Exception as e:
            # print(f"Error at index {i}: {e}")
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
    
    Returns:
        tuple: (competition_score, metrics_dict)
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
    try:
        competition_score = score(solution, submission, 'date_id')
    except Exception as e:
        print(f"Error in official score calculation: {e}")
        competition_score = 0.0
    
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
        
    return competition_score, metrics
