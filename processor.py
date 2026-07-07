import pandas as pd
import numpy as np
import os
from ml_imputer import SmartImputer
from sklearn.impute import KNNImputer

class DataProcessor:
    def __init__(self, file_path):
        """Initializes the processor and loads data with robust encoding and NA handling."""
        self.summary = {
            "rows_before": 0,
            "rows_after": 0,
            "duplicates_removed": 0,
            "dropped_columns": [],
            "filled_values": {},
            "encoding": "UTF-8"
        }
        
        self.df = self._load_data(file_path)
        self.summary["rows_before"] = len(self.df)
        self.smart_imputer = SmartImputer()

    def _load_data(self, path):
        """Robust loader that handles various file formats and common NA placeholders."""
        ext = os.path.splitext(path)[-1].lower()
        # Including -200 and other placeholders to ensure they are treated as NaN immediately
        na_vals = ["?", "n/a", "NA", "None", -200, "-200", "nan", "NaN", ""]
        
        try:
            if ext == '.csv':
                # Use python engine for better separator detection
                return pd.read_csv(path, na_values=na_vals, sep=None, engine='python')
            elif ext in ['.xls', '.xlsx']:
                return pd.read_excel(path, na_values=na_vals)
            elif ext == '.json':
                return pd.read_json(path)
            else:
                raise ValueError(f"Unsupported file format: {ext}")
        except Exception:
            # Fallback for encoding issues common in CSVs
            return pd.read_csv(path, na_values=na_vals, encoding='ISO-8859-1')

    def remove_duplicates(self):
        """Removes duplicate rows and explicitly updates the summary count."""
        initial_len = len(self.df)
        self.df = self.df.drop_duplicates().reset_index(drop=True)
        self.summary["duplicates_removed"] = initial_len - len(self.df)

    def drop_unnecessary_columns(self):
        """Removes columns that are entirely empty or have no variance (constant values)."""
        cols_to_drop = [col for col in self.df.columns 
                        if self.df[col].isnull().all() or self.df[col].nunique() <= 1]
        
        if cols_to_drop:
            self.df.drop(columns=cols_to_drop, inplace=True)
            self.summary["dropped_columns"] = cols_to_drop

    def handle_missing_values(self):
        """AI-Driven Imputation using Mean, Median, KNN, or Interpolation."""
        # Train the imputer on the current dataset patterns
        if not self.smart_imputer.is_trained:
            self.smart_imputer.train_on_dataset(self.df)
        
        for col in self.df.columns:
            m_count = self.df[col].isnull().sum()
            if m_count == 0:
                continue
            
            # Numeric logic: Uses AI to select between Mean, Median, KNN, or Interpolation
            if pd.api.types.is_numeric_dtype(self.df[col]):
                method = self.smart_imputer.predict_method(self.df[col])
                self._apply_impute(col, method)
                
                # RECURSIVE SAFETY: If NaNs remain (e.g., at edges of interpolation), use median
                if self.df[col].isnull().sum() > 0:
                    self.df[col] = self.df[col].fillna(self.df[col].median())
                    self.summary["filled_values"][col] = f" ({method}) + Fallback (Median)"
                else:
                    self.summary["filled_values"][col] = f" Selected: {method}"

            # Categorical logic: Always uses Mode
            else:
                mode_val = self.df[col].mode()
                fill_val = mode_val[0] if not mode_val.empty else "Unknown"
                self.df[col] = self.df[col].fillna(fill_val)
                self.summary["filled_values"][col] = "Mode"

    def _apply_impute(self, col, method):
        """Helper to execute the specific imputation technique."""
        if method == 'mean':
            self.df[col] = self.df[col].fillna(self.df[col].mean())
        elif method == 'median':
            self.df[col] = self.df[col].fillna(self.df[col].median())
        elif method == 'knn':
            # Reshape for sklearn requirement
            imputer = KNNImputer(n_neighbors=5)
            self.df[col] = imputer.fit_transform(self.df[[col]]).flatten()
        elif method == 'interpolation':
            # Use linear interpolation and backfill for leading NaNs
            self.df[col] = self.df[col].interpolate(method='linear').fillna(method='bfill')

    def run_all(self):
        """Main execution pipeline to clean the data and update final stats."""
        self.remove_duplicates()
        self.drop_unnecessary_columns()
        self.handle_missing_values()
        
        # Ensure the final row count is captured for the UI
        self.summary["rows_after"] = len(self.df)
        return self.df, self.summary