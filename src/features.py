
import pandas as pd
import numpy as np

class AdvancedFeatureEngineer:
    """
    Advanced feature engineering for market prediction.
    Creates lagged features, rolling statistics, interactions, and more.
    """
    
    def __init__(self):
        self.feature_groups = {
            'M': [],  # Market
            'E': [],  # Economic
            'I': [],  # Interest
            'P': [],  # Price
            'V': [],  # Volatility
            'S': [],  # Sentiment
            'D': [],  # Dummy
        }
        self.created_features = []
    
    def identify_feature_groups(self, df):
        """Identify feature groups"""
        for col in df.columns:
            if col not in ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']:
                prefix = col[0]
                if prefix in self.feature_groups:
                    self.feature_groups[prefix].append(col)
        return self.feature_groups
    
    def create_lagged_features(self, df, feature_cols, lags=[1, 2, 3, 5, 10]):
        """Create lagged versions of features"""
        df_eng = df.copy()
        
        for col in feature_cols:
            if col in df.columns:
                for lag in lags:
                    lag_col = f"{col}_lag{lag}"
                    df_eng[lag_col] = df[col].shift(lag)
                    self.created_features.append(lag_col)
        
        return df_eng
    
    def create_rolling_features(self, df, feature_cols, windows=[5, 10, 20, 50]):
        """Create rolling statistics"""
        df_eng = df.copy()
        
        for col in feature_cols:
            if col in df.columns:
                for window in windows:
                    # Rolling mean
                    df_eng[f"{col}_rollmean_{window}"] = df[col].rolling(window).mean()
                    # Rolling std
                    df_eng[f"{col}_rollstd_{window}"] = df[col].rolling(window).std()
                    # Rolling min/max
                    df_eng[f"{col}_rollmin_{window}"] = df[col].rolling(window).min()
                    df_eng[f"{col}_rollmax_{window}"] = df[col].rolling(window).max()
                    
                    self.created_features.extend([
                        f"{col}_rollmean_{window}",
                        f"{col}_rollstd_{window}",
                        f"{col}_rollmin_{window}",
                        f"{col}_rollmax_{window}"
                    ])
        
        return df_eng
    
    def create_interaction_features(self, df, feature_groups):
        """Create interaction features between important groups"""
        df_eng = df.copy()
        
        # Key interactions
        interactions = [
            ('M', 'V'),  # Market x Volatility
            ('M', 'E'),  # Market x Economic
            ('V', 'E'),  # Volatility x Economic
            ('P', 'V'),  # Price x Volatility
        ]
        
        for group1, group2 in interactions:
            if group1 in feature_groups and group2 in feature_groups:
                cols1 = feature_groups[group1][:3]  # Top 3 from each group
                cols2 = feature_groups[group2][:3]
                
                for col1 in cols1:
                    for col2 in cols2:
                        if col1 in df.columns and col2 in df.columns:
                            # Multiply
                            df_eng[f"{col1}_x_{col2}"] = df[col1] * df[col2]
                            # Ratio
                            if df[col2].abs().sum() > 0:
                                df_eng[f"{col1}_div_{col2}"] = df[col1] / (df[col2] + 1e-8)
                            
                            self.created_features.extend([
                                f"{col1}_x_{col2}",
                                f"{col1}_div_{col2}"
                            ])
        
        return df_eng
    
    def create_momentum_features(self, df, feature_cols, windows=[5, 10, 20]):
        """Create momentum/change features"""
        df_eng = df.copy()
        
        for col in feature_cols:
            if col in df.columns:
                for window in windows:
                    # Rate of change
                    df_eng[f"{col}_roc_{window}"] = df[col].pct_change(window)
                    # Momentum (current vs N periods ago)
                    df_eng[f"{col}_mom_{window}"] = df[col] - df[col].shift(window)
                    
                    self.created_features.extend([
                        f"{col}_roc_{window}",
                        f"{col}_mom_{window}"
                    ])
        
        return df_eng
    
    def create_volatility_features(self, df):
        """Create volatility-related features"""
        df_eng = df.copy()
        
        if 'forward_returns' in df.columns:
            # Realized volatility
            for window in [5, 10, 20, 50]:
                df_eng[f"realized_vol_{window}"] = df['forward_returns'].rolling(window).std()
                self.created_features.append(f"realized_vol_{window}")
            
            # Create Sharpe Target (Return / Vol)
            # We use 20-day vol as the risk normalizer
            if 'forward_returns' in df.columns:
                 vol = df['forward_returns'].rolling(20).std()
                 df_eng['target_sharpe'] = df['forward_returns'] / (vol + 1e-6)
                 # Clip extreme values (e.g. low vol noise)
                 df_eng['target_sharpe'] = df_eng['target_sharpe'].clip(-5, 5)
        
        return df_eng
    
    def create_regime_features(self, df):
        """Create market regime indicators"""
        df_eng = df.copy()
        
        if 'forward_returns' in df.columns:
            # Bull/bear indicator
            returns_ma = df['forward_returns'].rolling(50).mean()
            returns_std = df['forward_returns'].rolling(50).std()
            
            df_eng['bull_market'] = (df['forward_returns'] > returns_ma + returns_std).astype(int)
            df_eng['bear_market'] = (df['forward_returns'] < returns_ma - returns_std).astype(int)
            
            self.created_features.extend(['bull_market', 'bear_market'])
        
        return df_eng

    def create_volatility_clustering_features(self, df):
        """Create volatility clustering features (GARCH-like)"""
        df_eng = df.copy()
        
        if 'forward_returns' in df.columns:
            # Volatility clustering: current vol vs recent vol
            for window in [5, 10, 20]:
                vol_current = df['forward_returns'].rolling(window).std()
                vol_recent = df['forward_returns'].rolling(window * 2).std()
                
                df_eng[f'vol_cluster_ratio_{window}'] = vol_current / (vol_recent + 1e-8)
                df_eng[f'vol_acceleration_{window}'] = vol_current - vol_recent
                
                self.created_features.extend([
                    f'vol_cluster_ratio_{window}',
                    f'vol_acceleration_{window}'
                ])
            
            # Volatility persistence (autocorrelation of squared returns)
            squared_returns = df['forward_returns'] ** 2
            for lag in [1, 2, 5]:
                df_eng[f'vol_persistence_lag{lag}'] = squared_returns.rolling(20).corr(squared_returns.shift(lag))
                self.created_features.append(f'vol_persistence_lag{lag}')
                
            # --- GARCH-like Recursion (Exponential Moving Variance) ---
            # sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
            # We approximate this with EWMA of squared returns which is essentially IGARCH.
            # 3 different decay speeds (beta ~ 0.9, 0.95, 0.99)
            
            r2 = df['forward_returns'] ** 2
            for span in [10, 20, 60]:
                # EWMA of squared returns -> Variance forecast
                garch_var = r2.ewm(span=span, adjust=False).mean()
                df_eng[f'garch_vol_{span}'] = np.sqrt(garch_var)
                
                # Volatility shock: Current realized / GARCH forecast
                # realized_vol_5 (if computed) vs garch
                if 'realized_vol_5' in df_eng.columns:
                     df_eng[f'vol_shock_garch_{span}'] = df_eng['realized_vol_5'] / (df_eng[f'garch_vol_{span}'] + 1e-8)
                
                self.created_features.extend([f'garch_vol_{span}', f'vol_shock_garch_{span}'])
        
        return df_eng

    def create_momentum_decay_features(self, df, feature_cols):
        """Create momentum decay features (exponential decay)"""
        df_eng = df.copy()
        
        for col in feature_cols[:10]:  # Limit to top 10 features
            if col in df.columns:
                # Exponential weighted moving average (decay factors)
                for alpha in [0.1, 0.3, 0.5]:
                    ewma = df[col].ewm(alpha=alpha, adjust=False).mean()
                    df_eng[f'{col}_ewma_{alpha}'] = ewma
                    df_eng[f'{col}_ewma_resid_{alpha}'] = df[col] - ewma
                    
                    self.created_features.extend([
                        f'{col}_ewma_{alpha}',
                        f'{col}_ewma_resid_{alpha}'
                    ])
                
                # Momentum decay rate (how fast momentum fades)
                momentum_5 = df[col] - df[col].shift(5)
                momentum_10 = df[col] - df[col].shift(10)
                df_eng[f'{col}_mom_decay'] = momentum_5 / (momentum_10 + 1e-8)
                self.created_features.append(f'{col}_mom_decay')
        
        return df_eng

    def create_correlation_features(self, df, feature_groups):
        """Create cross-asset correlation features"""
        df_eng = df.copy()
        
        # Get key features from different groups
        key_features = []
        for group in ['M', 'V', 'E', 'P']:
            if group in feature_groups and feature_groups[group]:
                key_features.extend(feature_groups[group][:3])
        
        if len(key_features) >= 2:
            # Rolling correlation between market and volatility features
            col1, col2 = key_features[0], key_features[1]
            if col1 in df.columns and col2 in df.columns:
                for window in [10, 20, 50]:
                    df_eng[f'{col1}_{col2}_corr_{window}'] = df[col1].rolling(window).corr(df[col2])
                    self.created_features.append(f'{col1}_{col2}_corr_{window}')
            
            # Correlation between returns and key features
            if 'forward_returns' in df.columns and len(key_features) > 0:
                for col in key_features[:5]:
                    if col in df.columns:
                        for window in [20, 50]:
                            df_eng[f'returns_{col}_corr_{window}'] = df['forward_returns'].rolling(window).corr(df[col])
                            self.created_features.append(f'returns_{col}_corr_{window}')
        
        return df_eng

    def create_enhanced_regime_features(self, df):
        """Enhanced regime detection features"""
        df_eng = df.copy()
        
        if 'forward_returns' in df.columns:
            # Enhanced regime detection: trend strength
            returns_ma_20 = df['forward_returns'].rolling(20).mean()
            returns_std_20 = df['forward_returns'].rolling(20).std()
            df_eng['trend_strength'] = (returns_ma_20 / (returns_std_20 + 1e-8)).abs()
            
            # Market state: 0=neutral, 1=bull, -1=bear
            if 'bull_market' in df_eng.columns and 'bear_market' in df_eng.columns:
                df_eng['market_state'] = df_eng['bull_market'] - df_eng['bear_market']
            else:
                returns_ma = df['forward_returns'].rolling(50).mean()
                returns_std = df['forward_returns'].rolling(50).std()
                bull = (df['forward_returns'] > returns_ma + returns_std).astype(int)
                bear = (df['forward_returns'] < returns_ma - returns_std).astype(int)
                df_eng['market_state'] = bull - bear
            
            # Regime duration (how long in current regime)
            df_eng['regime_duration'] = (df_eng['market_state'] == df_eng['market_state'].shift(1)).astype(int).groupby((df_eng['market_state'] != df_eng['market_state'].shift(1)).cumsum()).cumsum()
            
            self.created_features.extend(['trend_strength', 'market_state', 'regime_duration'])
        
        return df_eng
    
    def engineer_features(self, df, use_all=True):
        """Main feature engineering function"""
        print("=" * 70)
        print("ADVANCED FEATURE ENGINEERING")
        print("=" * 70)
        
        df_eng = df.copy()
        
        # Identify feature groups
        feature_groups = self.identify_feature_groups(df)
        print(f"\nFeature groups identified:")
        for group, cols in feature_groups.items():
            if cols:
                print(f"  {group}: {len(cols)} features")
        
        # Get all feature columns
        exclude = ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
        feature_cols = [c for c in df.columns if c not in exclude]
        
        print(f"\nTotal base features: {len(feature_cols)}")
        
        # Create features
        print("\n1. Creating lagged features...")
        df_eng = self.create_lagged_features(df_eng, feature_cols[:20], lags=[1, 2, 5])  # Limit to avoid explosion
        
        print("2. Creating rolling features...")
        # Use key features for rolling stats
        key_features = []
        for group in ['M', 'V', 'E', 'P']:
            if feature_groups[group]:
                key_features.extend(feature_groups[group][:5])
        
        df_eng = self.create_rolling_features(df_eng, key_features[:15], windows=[5, 10, 20])
        
        print("3. Creating interaction features...")
        df_eng = self.create_interaction_features(df_eng, feature_groups)
        
        print("4. Creating momentum features...")
        df_eng = self.create_momentum_features(df_eng, key_features[:10], windows=[5, 10])
        
        print("5. Creating volatility features...")
        df_eng = self.create_volatility_features(df_eng)
        
        print("6. Creating regime features...")
        df_eng = self.create_regime_features(df_eng)
        
        # Add polynomial features for momentum
        mom_cols = [c for c in df_eng.columns if 'mom' in c]
        for col in mom_cols[:5]:  # Limit to 5
            df_eng[f"{col}_squared"] = df_eng[col] ** 2
            self.created_features.append(f"{col}_squared")

        # Enhanced regime: High vol regime
        if 'realized_vol_20' in df_eng.columns:
            df_eng['high_vol_regime'] = (df_eng['realized_vol_20'] > df_eng['realized_vol_20'].rolling(100).mean() + df_eng['realized_vol_20'].rolling(100).std()).astype(int)
            self.created_features.append('high_vol_regime')
        
        # --- ENHANCED FEATURES V1 ---
        print("\n7. Creating volatility clustering features...")
        df_eng = self.create_volatility_clustering_features(df_eng)
        
        print("8. Creating momentum decay features...")
        key_features = []
        for group in ['M', 'V', 'E', 'P']:
            if feature_groups[group]:
                key_features.extend(feature_groups[group][:5])
        df_eng = self.create_momentum_decay_features(df_eng, key_features[:10])
        
        print("9. Creating correlation features...")
        df_eng = self.create_correlation_features(df_eng, feature_groups)
        
        print("10. Creating enhanced regime features...")
        df_eng = self.create_enhanced_regime_features(df_eng)
        
        # --- ENHANCED FEATURES V2 (from Cell 39) ---
        print("11. Creating V2 features (Trend, Interactions V2, Time Decay)...")
        # 3. Trend strength indicators
        if 'forward_returns' in df.columns:
            returns = df['forward_returns']
            for window in [10, 20, 50]:
                sma = returns.rolling(window).mean()
                df_eng[f'trend_strength_{window}'] = (returns - sma) / (returns.rolling(window).std() + 1e-8)
                df_eng[f'above_sma_{window}'] = (returns > sma).astype(int)
        
        # 4. Feature interactions (more sophisticated) - V2
        key_features_v2 = []
        for prefix in ['M', 'V', 'E']:
            prefix_cols = [c for c in feature_cols if c.startswith(prefix)]
            if prefix_cols:
                key_features_v2.extend(prefix_cols[:3])
        
        # Create ratio features
        for i, col1 in enumerate(key_features_v2[:5]):
            for col2 in key_features_v2[i+1:min(i+3, len(key_features_v2))]:
                if col1 in df_eng.columns and col2 in df_eng.columns:
                    df_eng[f'{col1}_div_{col2}_v2'] = df_eng[col1] / (df_eng[col2].abs() + 1e-8)
                    df_eng[f'{col1}_minus_{col2}_v2'] = df_eng[col1] - df_eng[col2]
        
        # 5. Time decay features (recent data more important)
        if 'date_id' in df.columns:
            max_date = df['date_id'].max()
            df_eng['time_decay'] = np.exp(-(max_date - df['date_id']) / 1000)
        
        # 6. Regime change detection - V2
        if 'forward_returns' in df.columns:
            returns = df['forward_returns']
            short_ma = returns.rolling(10).mean()
            long_ma = returns.rolling(50).mean()
            df_eng['regime_change'] = ((short_ma > long_ma) != (short_ma.shift(1) > long_ma.shift(1))).astype(int)
            df_eng['bull_regime'] = (short_ma > long_ma).astype(int)
            
        # --- STOCHASTIC FEATURES ---
        print("12. Creating stochastic features (HMM, SDE, Kalman)...")
        try:
            from src.stochastic_features import StochasticFeatureEngineer
            sfe = StochasticFeatureEngineer(verbose=False)
            df_eng = sfe.engineer_features(df_eng)
        except ImportError:
            print("⚠️  Could not import StochasticFeatureEngineer. Skipping.")
        except Exception as e:
            print(f"⚠️  Error creating stochastic features: {e}")
            
        print(f"\n✅ Feature engineering complete!")
        print(f"   Original features: {len(feature_cols)}")
        print(f"   Total features: {len(df_eng.columns)}")
        
        return df_eng
