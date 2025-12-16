
"""
RL Predictor using PPO from stable-baselines3.
"""

import numpy as np
import pandas as pd
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sklearn.preprocessing import RobustScaler

try:
    from src.rl_env import MarketEnv
except ImportError:
    from .rl_env import MarketEnv # Relative import if package

class RLPredictor:
    """
    Wrapper for RL Agent to behave like other Predictors.
    """
    
    def __init__(self, selected_features, total_timesteps=100000, learning_rate=0.0003):
        self.selected_features = selected_features
        self.total_timesteps = total_timesteps
        self.learning_rate = learning_rate
        
        self.model = None
        self.scaler = RobustScaler()
        self.is_trained = False
        self.model_type = 'rl_ppo'
        
    def train(self, train_eng, start_idx=1000):
        print("Training RL (PPO) Agent...")
        
        # Prepare Data
        valid_data = train_eng.iloc[start_idx:].copy()
        valid_data = valid_data.dropna(subset=['market_forward_excess_returns'] + self.selected_features)
        
        # Scale features
        # Note: RL agents benefit greatly from normalized inputs
        X_raw = valid_data[self.selected_features].values
        X_raw = np.nan_to_num(X_raw)
        
        self.scaler.fit(X_raw)
        # We need to construct a DataFrame with SCALED features for the Env
        X_scaled = self.scaler.transform(X_raw)
        
        df_scaled = pd.DataFrame(X_scaled, columns=self.selected_features)
        df_scaled['market_forward_excess_returns'] = valid_data['market_forward_excess_returns'].values
        
        # Create Environment
        # Vectorized environment is usually better
        env = DummyVecEnv([lambda: MarketEnv(df_scaled, self.selected_features)])
        
        # Initialize Agent
        self.model = PPO(
            "MlpPolicy", 
            env, 
            learning_rate=self.learning_rate,
            verbose=1,
            device='cpu' # Safest for compat, 'cuda'/ 'mps' if supported
        )
        
        # Train
        self.model.learn(total_timesteps=self.total_timesteps)
        
        # Remove logger to allow pickling (fixes TypeError: cannot pickle 'TextIOWrapper')
        self.model._logger = None
        
        self.is_trained = True
        print("✅ RL Agent trained!")
        return self
        
    def predict_return(self, train_eng, row_idx):
        """
        Predict 'return' proxy. 
        Note: RL outputs ACTION (Allocation).
        We want to mimic a 'return' signal so the stacker knows what to do.
        High allocation -> High expected return.
        
        The stacker expects a scalar roughly proportional to return.
        Since RL output is [0, 2], we can map it.
        Or we can just return the allocation directly.
        """
        if not self.is_trained or self.model is None:
            return 0.0
            
        try:
            # Extract single row feature
            if row_idx not in train_eng.index: return 0.0
            
            row_data = train_eng.loc[[row_idx], self.selected_features].values
            row_data = np.nan_to_num(row_data)
            
            # Scale
            row_scaled = self.scaler.transform(row_data)
            
            # Predict
            action, _states = self.model.predict(row_scaled[0], deterministic=True)
            
            # Action is allocation [0, 2]
            return float(action[0])
            
        except:
            return 0.0
