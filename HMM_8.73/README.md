# HMM Regime Switching Strategy
**Score: 8.73**

## Contents
- `hmm_17_strategy.pkl`: The strategy object (pickled). Requires `src` module to be in path to load.
- `submission_hmm_873.csv`: The submission file generated for the competition.

## Description
This strategy uses a 3-State Hidden Markov Model to detect market regimes (Bull/Bear/Crash) and dynamically adjusts the leverage of a Quant Volatility Targeting strategy.
- Low Volatility: 1.5x Leverage
- Mid Volatility: 1.0x Leverage
- High Volatility: 0.5x Leverage
