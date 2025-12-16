
"""
Custom Gym Environment for Hull Tactical Market Prediction.
Optimizes for Sharpe Ratio.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class MarketEnv(gym.Env):
    """
    Market Environment for RL trading agent.
    
    State: Window of features (flattened or sequence)
    Action: Continuous allocation [0, 2]
    Reward: Change in Sharpe Ratio (or Differential Sharpe)
    """
    
    def __init__(self, df, feature_cols, target_col='market_forward_excess_returns', window_size=1):
        super(MarketEnv, self).__init__()
        
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.window_size = window_size
        
        # Define Action Space: Continuous allocation between 0 and 2
        # Box(low, high, shape)
        self.action_space = spaces.Box(low=0.0, high=2.0, shape=(1,), dtype=np.float32)
        
        # Define Observation Space: Features
        # If window_size > 1, state is bigger
        self.input_shape = (len(feature_cols) * window_size, )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=self.input_shape, 
            dtype=np.float32
        )
        
        # State variables
        self.current_step = 0
        self.positions = []
        self.returns = []
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Start from beginning
        # (For training, we might want random start?)
        self.current_step = self.window_size
        self.positions = []
        self.returns = []
        
        return self._get_observation(), {}
        
    def _get_observation(self):
        # Get features for current step
        # If window > 1, we stack valid previous rows?
        # For simplicity, let's assume window=1 for now (tabular RL)
        obs = self.df.iloc[self.current_step][self.feature_cols].values
        
        # Handle Nans
        obs = np.nan_to_num(obs)
        return obs.astype(np.float32)
        
    def step(self, action):
        # Execute action
        allocation = float(action[0])
        self.positions.append(allocation)
        
        # Get market return for this step (forward looking reward)
        # Note: step() is usually called AT observation t.
        # We take action. Market moves t -> t+1.
        # Reward is based on return of t -> t+1.
        
        market_return = self.df.iloc[self.current_step][self.target_col]
        if np.isnan(market_return): market_return = 0.0
        
        # Calculate strategy return
        strat_return = allocation * market_return
        self.returns.append(strat_return)
        
        # Reward: Differential Sharpe Calculation?
        # Simple Reward: Return - Penalty * Volatility?
        # Or just Return for now, and let PPO figure it out?
        # Better: Incremental Sharpe.
        
        # Check Differential Sharpe Formula:
        # A_t = A_{t-1} + n (R_t - A_{t-1})
        # B_t = B_{t-1} + n (R_t^2 - B_{t-1})
        # D_t = (B_{t-1} * (R_t - A_{t-1}) - 0.5 * A_{t-1} * (R_t^2 - B_{t-1})) / (B_{t-1} - A_{t-1}^2)^(1.5)
        # Often too complex for fast RL.
        
        # Simple Proxy: Return (if we want max return)
        # But we want Sharpe.
        # Let's use Return - 0.5 * (Return^2) (Approx mean-variance utility with risk aversion 1)
        # This penalizes high variance.
        
        # Or: Reward = Returns [- Penalty if allocation violates constraints?]
        # Alloc is clipped by box space.
        
        reward = strat_return
        
        # Penalize volatility? 
        # reward = strat_return - 0.1 * abs(strat_return) # No that's not vol.
        
        # Move forward
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        truncated = False
        
        info = {'return': strat_return}
        
        if terminated:
            next_obs = np.zeros(self.input_shape, dtype=np.float32)
        else:
            next_obs = self._get_observation()
            
        return next_obs, reward, terminated, truncated, info

