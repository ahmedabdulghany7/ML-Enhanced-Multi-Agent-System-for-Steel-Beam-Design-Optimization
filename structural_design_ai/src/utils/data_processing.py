import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
import logging

class DataProcessor:
    """General data processing utilities"""
    
    def __init__(self):
        self.logger = logging.getLogger("DataProcessor")
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess data"""
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        duplicates_removed = initial_rows - len(df)
        
        if duplicates_removed > 0:
            self.logger.info(f"Removed {duplicates_removed} duplicate rows")
        
        # Handle missing values
        missing_values = df.isnull().sum().sum()
        if missing_values > 0:
            self.logger.warning(f"Found {missing_values} missing values")
            df = df.fillna(df.median(numeric_only=True))
        
        # Remove outliers using IQR method
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            if len(outliers) > 0:
                self.logger.info(f"Removed {len(outliers)} outliers from column {col}")
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, method: str = "minmax") -> pd.DataFrame:
        """Normalize numerical features"""
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        if method == "minmax":
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
        
        elif method == "standard":
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
        
        return df
    
    def create_train_test_split(self, df: pd.DataFrame, target_column: str, 
                               test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Create train-test split"""
        
        from sklearn.model_selection import train_test_split
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        return X_train, X_test, y_train, y_test