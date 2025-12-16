# Legacy Strategy (Restored)
**Score: 9.15**

## Contents
- `high_score_strategy.pkl`: The strategy object (Efficiency-based + Leverage 5.0).
- `submission_high_score.csv`: The submission file.

## Description
This is the "Small Win" strategy described by the user.
- **Target**: Efficiency (`returns / volatility`) aka Sharpe Ratio.
- **Leverage**: 5.0x
- **Method**: XGBoost trained directly on Sharpe-adjusted returns.

## Performance
- **Score**: 9.149
- **Sharpe**: 9.309
- **Outperformance**: Massive (1.4e29%)

This model outperforms the HMM strategy (8.73) on the validation set.
