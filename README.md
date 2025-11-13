# Hull Tactical Market Prediction - Markov Chain Approach

This project implements a **Markov Chain-based strategy** for predicting optimal S&P 500 allocations in the Hull Tactical Market Prediction Kaggle competition.

## 📋 Overview

The goal is to beat the S&P 500 market returns while maintaining volatility ≤ 120% of market volatility. Our approach uses discrete-time Markov chains to model market state transitions and predict future returns.

## 🎯 Competition Objective

- Predict **daily allocation** to S&P 500 (0-2 range, where 0 = 0%, 1 = 100%, 2 = 200% with leverage)
- Maximize a modified Sharpe ratio that penalizes:
  - High volatility relative to market
  - Underperformance vs market returns
- Handle extensive missing data (especially in historical records)

## 🔬 Methodology

### 1. **Markov Chain Model**

We discretize continuous market returns into discrete states:
- **States**: e.g., {strong down, down, neutral, up, strong up}
- **Transition Matrix**: Learned from historical return patterns
- **Prediction**: Use current state + transition probabilities → expected return

```
State discretization: Returns → {S0, S1, ..., Sn}
Transition matrix: P[Si → Sj] = P(state j | state i)
Expected return: E[R | Si] = Σ P[Si → Sj] * E[Rj]
```

### 2. **Betting Strategy**

Convert predicted returns to allocations:
- Base allocation = 1.0 (100% market exposure)
- Adjust based on excess return vs risk-free rate
- Scale by tunable `scaling_factor` parameter
- Clip to valid range [0, 2]

```python
allocation = clip(base + excess_return * scaling_factor, 0, 2)
```

### 3. **Key Features**

- **Stateful prediction**: Uses lagged returns (no forward-looking bias)
- **Risk management**: Incorporates risk-free rate in decision
- **Volatility awareness**: Can scale allocations by volatility
- **Percentile-based states**: Adapts to return distribution

## 📁 Project Structure

```
hull-tactical-market-prediction/
├── markov_chain_analysis.ipynb  # Main analysis notebook
├── submission.py                # Kaggle submission script
├── train.csv                    # Training data (9,023 days)
├── test.csv                     # Test data structure
├── markov_model.pkl            # Saved Markov model
├── betting_strategy.pkl        # Saved betting strategy
├── kaggle_evaluation/          # Evaluation API
└── README.md                   # This file
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 1. Run the Analysis Notebook

Open and run `markov_chain_analysis.ipynb`:

```bash
jupyter notebook markov_chain_analysis.ipynb
```

This will:
1. ✅ Explore and visualize the data
2. ✅ Train the Markov Chain model
3. ✅ Backtest the strategy
4. ✅ Calculate performance metrics
5. ✅ Save models for submission

### 2. Make a Submission

```bash
python submission.py
```

This script:
- Loads trained models
- Integrates with Kaggle evaluation API
- Makes predictions for each test row
- Submits allocations

## 📊 Model Performance

### Backtest Metrics (Example)

```
Portfolio Cumulative Return...... XX.XX%
Market Cumulative Return......... XX.XX%
Portfolio Sharpe Ratio........... X.XXX
Market Sharpe Ratio.............. X.XXX
Portfolio Volatility (Ann.)...... XX.XX%
Market Volatility (Ann.)......... XX.XX%
Volatility Ratio................. X.XX
Max Drawdown..................... -XX.XX%
Average Allocation............... X.XXX
```

## 🔧 Hyperparameters

### Markov Chain Model
- `n_states`: Number of discrete states (default: 7)
  - More states = finer granularity but more noise
  - Fewer states = more stable but less responsive
- `use_percentiles`: Use percentile-based binning (default: True)
  - Ensures balanced state distribution

### Betting Strategy
- `base_allocation`: Neutral position (default: 1.0)
- `max_leverage`: Maximum allocation (default: 2.0)
- `scaling_factor`: Sensitivity to predicted returns (default: 25.0)
  - **Key tuning parameter!**
  - Higher = more aggressive allocation changes
  - Lower = more conservative, closer to buy-and-hold

## 🎛️ Parameter Tuning

The notebook includes a hyperparameter tuning section. To optimize:

```python
tuning_results = tune_parameters(
    train_df,
    n_states_range=[5, 7, 9],
    scaling_factors=[10, 20, 30, 40, 50]
)
```

## 📈 Visualizations

The notebook generates:
1. **Missing data patterns** over time
2. **Return distributions** (forward, excess, risk-free)
3. **Transition matrix heatmap** (state transition probabilities)
4. **Cumulative returns** (portfolio vs market)
5. **Allocation trajectory** over time
6. **Rolling Sharpe ratio** comparison

## 🧠 Why Markov Chains?

### Advantages
✅ **Captures regime changes**: Market shifts between bull/bear states  
✅ **Simple yet effective**: Minimal assumptions, easy to interpret  
✅ **Memory efficient**: Only needs current state, not full history  
✅ **Non-parametric**: No distributional assumptions about returns  
✅ **Handles non-stationarity**: Can retrain on recent data  

### Limitations
⚠️ **Markov assumption**: Future depends only on current state  
⚠️ **State discretization**: Information loss from binning  
⚠️ **Stationarity**: Assumes transition probabilities don't change drastically  

## 🔄 Future Improvements

1. **Higher-order Markov chains**: Use multiple past states
2. **Feature-augmented states**: Include volatility, momentum in state definition
3. **Ensemble methods**: Combine with other models (ML, technical indicators)
4. **Adaptive parameters**: Adjust scaling factor based on market regime
5. **Online learning**: Update transition matrix with new data
6. **Volatility targeting**: Explicitly constraint portfolio volatility

## 📚 Data Dictionary

### Training Data (`train.csv`)
- `date_id`: Trading day identifier
- `M*`: Market dynamics/technical features
- `E*`: Macro economic features
- `I*`: Interest rate features
- `P*`: Price/valuation features
- `V*`: Volatility features
- `S*`: Sentiment features
- `D*`: Dummy/binary features
- `forward_returns`: Next-day S&P 500 return (target)
- `risk_free_rate`: Federal funds rate
- `market_forward_excess_returns`: Returns relative to 5-year mean

### Test Data (`test.csv`)
- Same features as training (except targets)
- `lagged_*`: Lagged versions of target variables (1-day delay)
- `is_scored`: Whether row is included in scoring

## 🏆 Competition Strategy

1. **Phase 1** (Model Training): Public test set is known → focus on tuning
2. **Phase 2** (Forecasting): Private test set collected after deadline → focus on robustness

Key considerations:
- Avoid overfitting to public leaderboard
- Ensure model generalizes to unseen market conditions
- Balance return maximization with volatility control

## 📞 Troubleshooting

### Models not found
```bash
# Re-run the notebook to generate pickle files
jupyter notebook markov_chain_analysis.ipynb
```

### Kaggle API errors
```bash
# Make sure kaggle_evaluation is in the directory
ls kaggle_evaluation/
```

### Low performance
- Try different `scaling_factor` values (10-50 range)
- Experiment with `n_states` (5-9 work well)
- Consider using more recent training data only

## 📜 License

This project is for educational and competition purposes.

## 🙏 Acknowledgments

- Kaggle and competition sponsors
- Efficient Market Hypothesis (for inspiration to challenge it!)
- Harry Markowitz (modern portfolio theory foundations)

---

**Good luck with the competition! 🎯📈**

