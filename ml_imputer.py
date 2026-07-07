import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error
from scipy.stats import ks_2samp, skew, kurtosis
import warnings

warnings.filterwarnings('ignore')

class SmartImputer:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.methods = ['mean', 'median', 'knn', 'interpolation']

    def get_column_features(self, series):
        """Extracts statistical features from a single column."""
        s = series.dropna()
        if s.empty or not np.issubdtype(s.dtype, np.number):
            return None
        
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = s[(s < (q1 - 1.5 * iqr)) | (s > (q3 + 1.5 * iqr))]
        
        return {
            'mean_val': s.mean(),
            'var_val': s.var(),
            'std_val': s.std(),
            'skewness': skew(s),
            'kurtosis': kurtosis(s),
            'unique_ratio': len(s.unique()) / len(s),
            'outlier_ratio': len(outliers) / len(s) if len(s) > 0 else 0,
            'missing_pct': series.isnull().sum() / len(series)
        }

    def evaluate_methods(self, original_s):
        """Tests remaining methods against ground truth to find the best fit."""
        ground_truth = original_s.dropna()
        if len(ground_truth) < 50: return None
        
        test_s = ground_truth.copy()
        mask = np.random.rand(len(test_s)) < 0.2
        test_s[mask] = np.nan
        
        imputers = {
            'mean': lambda x: x.fillna(x.mean()),
            'median': lambda x: x.fillna(x.median()),
            'interpolation': lambda x: x.interpolate(method='linear').fillna(method='bfill'),
            'knn': lambda x: pd.Series(KNNImputer(n_neighbors=5).fit_transform(x.values.reshape(-1, 1)).flatten(), index=x.index)
        }

        best_method, best_score = 'median', float('inf')
        for name, func in imputers.items():
            try:
                imputed = func(test_s.copy())
                # Scoring based on RMSE and Variance preservation
                rmse = np.sqrt(mean_squared_error(ground_truth, imputed))
                var_diff = abs(ground_truth.var() - imputed.var())
                ks_stat, _ = ks_2samp(ground_truth, imputed)
                
                score = rmse + var_diff + (ks_stat * 10)
                if score < best_score:
                    best_score, best_method = score, name
            except: continue
        return best_method

    def train_on_dataset(self, df):
        """Trains the RF model to predict the best imputer based on column features."""
        X, y = [], []
        for col in df.select_dtypes(include=[np.number]).columns:
            feat = self.get_column_features(df[col])
            best_m = self.evaluate_methods(df[col])
            if feat and best_m:
                X.append(list(feat.values()))
                y.append(best_m)
        
        if len(X) > 2:
            self.model.fit(X, y)
            self.is_trained = True

    def predict_method(self, series):
        """Predicts the best method for a new column. Fixes AttributeError."""
        if not self.is_trained: return 'median'
        feat = self.get_column_features(series)
        return self.model.predict([list(feat.values())])[0] if feat else 'median'