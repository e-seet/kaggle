"""
Market Regime Detection for Market Prediction

Detects different market regimes (bull/bear, high/low volatility) and
enables regime-aware modeling.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


class RegimeDetector:
    """
    Detects market regimes (bull/bear, high/low volatility).
    """
    
    def __init__(self, vol_threshold_percentile=75, return_threshold_percentile=75):
        """
        Args:
            vol_threshold_percentile: Percentile for high volatility threshold
            return_threshold_percentile: Percentile for bull market threshold
        """
        self.vol_threshold_percentile = vol_threshold_percentile
        self.return_threshold_percentile = return_threshold_percentile
        self.vol_threshold = None
        self.return_threshold = None
        self.is_fitted = False
    
    def fit(self, train_eng, start_idx=1000):
        """Fit regime detector on historical data"""
        # Calculate rolling volatility and returns
        if 'forward_returns' not in train_eng.columns:
            print("⚠️  forward_returns not found, cannot fit regime detector")
            return
        
        returns = train_eng.loc[start_idx:, 'forward_returns']
        
        # Calculate rolling volatility (20-day)
        vol_20 = returns.rolling(20).std() * np.sqrt(252)
        vol_20 = vol_20.dropna()
        
        # Calculate rolling returns (50-day)
        returns_50 = returns.rolling(50).mean()
        returns_50 = returns_50.dropna()
        
        # Set thresholds
        self.vol_threshold = np.percentile(vol_20, self.vol_threshold_percentile)
        self.return_threshold = np.percentile(returns_50, self.return_threshold_percentile)
        
        self.is_fitted = True
        print(f"✅ Regime detector fitted")
        print(f"   Volatility threshold: {self.vol_threshold:.4f}")
        print(f"   Return threshold: {self.return_threshold:.4f}")
    
    def detect_regime(self, train_eng, row_idx, lookback_window=20):
        """
        Detect current market regime.
        
        Returns:
            dict with regime information:
            - 'volatility_regime': 'high', 'normal', 'low'
            - 'market_regime': 'bull', 'bear', 'neutral'
            - 'combined_regime': combined classification
        """
        if not self.is_fitted:
            # Use default thresholds
            self.vol_threshold = 0.20  # 20% annualized
            self.return_threshold = 0.001  # 0.1% daily
        
        if 'forward_returns' not in train_eng.columns:
            return {
                'volatility_regime': 'normal',
                'market_regime': 'neutral',
                'combined_regime': 'normal_neutral'
            }
        
        # Get recent returns
        start = max(0, row_idx - lookback_window)
        recent_returns = train_eng.loc[start:row_idx, 'forward_returns'].dropna()
        
        if len(recent_returns) < 10:
            return {
                'volatility_regime': 'normal',
                'market_regime': 'neutral',
                'combined_regime': 'normal_neutral'
            }
        
        # Calculate current volatility
        current_vol = recent_returns.std() * np.sqrt(252)
        
        # Calculate current return trend
        current_return = recent_returns.mean()
        
        # Classify volatility regime
        if current_vol > self.vol_threshold * 1.2:
            vol_regime = 'high'
        elif current_vol < self.vol_threshold * 0.7:
            vol_regime = 'low'
        else:
            vol_regime = 'normal'
        
        # Classify market regime
        if current_return > self.return_threshold:
            market_regime = 'bull'
        elif current_return < -self.return_threshold:
            market_regime = 'bear'
        else:
            market_regime = 'neutral'
        
        combined = f"{vol_regime}_{market_regime}"
        
        return {
            'volatility_regime': vol_regime,
            'market_regime': market_regime,
            'combined_regime': combined,
            'volatility': current_vol,
            'return_trend': current_return
        }


class RegimeAwarePredictor:
    """
    Predictor that uses different models for different regimes.
    """
    
    def __init__(self, regime_detector, regime_predictors: Dict):
        """
        Args:
            regime_detector: RegimeDetector instance
            regime_predictors: Dict mapping regime names to predictor objects
                e.g., {'high_bull': predictor1, 'low_bear': predictor2, ...}
        """
        self.regime_detector = regime_detector
        self.regime_predictors = regime_predictors
        self.default_predictor = list(regime_predictors.values())[0] if regime_predictors else None
        self.is_trained = all(hasattr(p, 'is_trained') and p.is_trained for p in regime_predictors.values())
    
    def predict_return(self, train_eng, row_idx):
        """Predict using regime-appropriate model"""
        # Detect current regime
        regime_info = self.regime_detector.detect_regime(train_eng, row_idx)
        regime = regime_info['combined_regime']
        
        # Get appropriate predictor
        predictor = self.regime_predictors.get(regime, self.default_predictor)
        
        if predictor is None:
            return 0.0
        
        try:
            return predictor.predict_return(train_eng, row_idx)
        except:
            return 0.0


class RegimeClassifier:
    """
    ML-based regime classifier using features.
    """
    
    def __init__(self, classifier=None):
        """
        Args:
            classifier: Sklearn classifier (default: RandomForest)
        """
        self.classifier = classifier or RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_cols = None
    
    def prepare_features(self, train_eng, row_idx):
        """Prepare features for regime classification"""
        # Use key features for regime classification
        feature_cols = []
        
        # Volatility features
        if 'forward_returns' in train_eng.columns:
            recent_returns = train_eng.loc[max(0, row_idx-20):row_idx, 'forward_returns'].dropna()
            if len(recent_returns) > 0:
                feature_cols.append(recent_returns.std() * np.sqrt(252))  # Volatility
                feature_cols.append(recent_returns.mean())  # Mean return
                feature_cols.append(recent_returns.skew())  # Skewness
                feature_cols.append(recent_returns.kurtosis())  # Kurtosis
        
        # Market features (if available)
        for col in ['M1', 'M2', 'M3', 'V1', 'V2', 'V3']:
            if col in train_eng.columns and row_idx > 0:
                feature_cols.append(train_eng.loc[row_idx-1, col] if not pd.isna(train_eng.loc[row_idx-1, col]) else 0.0)
        
        return np.array(feature_cols) if feature_cols else np.array([0.0] * 10)
    
    def train(self, train_eng, start_idx=1000):
        """Train regime classifier"""
        X_list = []
        y_list = []
        
        # Define regimes based on volatility and returns
        for i in range(start_idx, len(train_eng)):
            try:
                if 'forward_returns' not in train_eng.columns:
                    continue
                
                # Get features
                features = self.prepare_features(train_eng, i)
                if len(features) == 0:
                    continue
                
                # Define regime label
                recent_returns = train_eng.loc[max(0, i-20):i, 'forward_returns'].dropna()
                if len(recent_returns) < 10:
                    continue
                
                vol = recent_returns.std() * np.sqrt(252)
                ret = recent_returns.mean()
                
                # Classify regime
                if vol > 0.25 and ret > 0.001:
                    regime = 'high_bull'
                elif vol > 0.25 and ret < -0.001:
                    regime = 'high_bear'
                elif vol < 0.15 and ret > 0.001:
                    regime = 'low_bull'
                elif vol < 0.15 and ret < -0.001:
                    regime = 'low_bear'
                else:
                    regime = 'normal_neutral'
                
                X_list.append(features)
                y_list.append(regime)
            except:
                continue
        
        if len(X_list) < 100:
            print(f"⚠️  Not enough data for regime classifier: {len(X_list)} samples")
            return
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train classifier
        self.classifier.fit(X_scaled, y)
        self.is_trained = True
        
        print(f"✅ Regime classifier trained on {len(X)} samples")
        print(f"   Regimes: {np.unique(y)}")
    
    def predict_regime(self, train_eng, row_idx):
        """Predict current regime"""
        if not self.is_trained:
            return 'normal_neutral'
        
        features = self.prepare_features(train_eng, row_idx)
        if len(features) == 0:
            return 'normal_neutral'
        
        features_scaled = self.scaler.transform([features])
        regime = self.classifier.predict(features_scaled)[0]
        return regime

