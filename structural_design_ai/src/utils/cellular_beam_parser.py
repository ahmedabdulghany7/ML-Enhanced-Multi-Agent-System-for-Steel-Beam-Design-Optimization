import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List
import logging

class CellularBeamDataProcessor:
    """Process cellular beam datasets for elastic and inelastic analysis"""
    
    def __init__(self):
        self.logger = logging.getLogger("CellularBeamProcessor")
        self.elastic_features = ['L', 'H', 'Do', 'WP', 'FW', 'led', 'TF', 'TW']
        self.inelastic_features = ['L', 'H', 'Do', 'WP', 'FW', 'Fy', 'Fu', 'Epsy', 'Epsu', 'led', 'TF', 'TW', 'LI', 'GI', 'lpf']
        
    def load_elastic_data(self, file_path: str) -> pd.DataFrame:
        """Load and preprocess elastic cellular beam data"""
        try:
            df = pd.read_csv(file_path)
            self.logger.info(f"Loaded elastic data: {df.shape}")
            
            # Validate columns
            required_cols = self.elastic_features + ['Elastic Load']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing columns: {missing_cols}")
            
            # Feature engineering
            df = self._add_elastic_features(df)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading elastic data: {str(e)}")
            raise
    
    def load_inelastic_data(self, file_path: str) -> pd.DataFrame:
        """Load and preprocess inelastic cellular beam data"""
        try:
            df = pd.read_csv(file_path)
            self.logger.info(f"Loaded inelastic data: {df.shape}")
            
            # Validate columns
            required_cols = self.inelastic_features + ['Load']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing columns: {missing_cols}")
            
            # Feature engineering
            df = self._add_inelastic_features(df)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading inelastic data: {str(e)}")
            raise
    
    def _add_elastic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features for elastic analysis"""
        # Geometric ratios
        df['H_to_L_ratio'] = df['H'] / df['L']
        df['Do_to_H_ratio'] = df['Do'] / df['H']
        df['TF_to_TW_ratio'] = df['TF'] / df['TW']
        
        # Section properties
        df['web_area'] = df['TW'] * (df['H'] - 2 * df['TF'])
        df['flange_area'] = 2 * df['TF'] * df['FW']
        df['total_area'] = df['web_area'] + df['flange_area']
        
        # Moment of inertia approximation
        df['moment_inertia'] = (df['FW'] * df['H']**3) / 12 - (df['FW'] - df['TW']) * (df['H'] - 2*df['TF'])**3 / 12
        
        # Opening effects
        df['opening_ratio'] = df['Do'] / df['H']
        df['led_to_Do_ratio'] = df['led'] / df['Do']
        
        return df
    
    def _add_inelastic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features for inelastic analysis"""
        # All elastic features
        df = self._add_elastic_features(df)
        
        # Material properties
        if 'Fy' in df.columns and 'Fu' in df.columns:
            df['yield_ratio'] = df['Fy'] / df['Fu']
        
        if 'Epsy' in df.columns and 'Epsu' in df.columns:
            df['strain_ratio'] = df['Epsy'] / df['Epsu']
        
        # Plasticity indicators
        df['plastic_modulus'] = df['moment_inertia'] / (df['H'] / 2)
        if 'Fy' in df.columns:
            df['yield_moment'] = df['plastic_modulus'] * df['Fy']
        
        # Geometric imperfections
        if 'LI' in df.columns and 'GI' in df.columns:
            df['imperfection_factor'] = df['LI'] * df['GI']
        
        if 'lpf' in df.columns:
            df['lpf_normalized'] = df['lpf'] / df['L']
        
        # Slenderness ratios
        df['web_slenderness'] = (df['H'] - 2*df['TF']) / df['TW']
        df['flange_slenderness'] = df['FW'] / (2 * df['TF'])
        
        return df
    
    def get_feature_importance_mapping(self) -> Dict[str, str]:
        """Get feature descriptions for explanation"""
        return {
            'L': 'Beam Length (mm)',
            'H': 'Beam Height (mm)', 
            'Do': 'Opening Diameter (mm)',
            'WP': 'Web Post Width (mm)',
            'FW': 'Flange Width (mm)',
            'led': 'Opening Lateral Distance (mm)',
            'TF': 'Flange Thickness (mm)',
            'TW': 'Web Thickness (mm)',
            'Fy': 'Yield Strength (MPa)',
            'Fu': 'Ultimate Strength (MPa)',
            'Epsy': 'Yield Strain',
            'Epsu': 'Ultimate Strain',
            'LI': 'Local Imperfection',
            'GI': 'Global Imperfection',
            'lpf': 'Lateral-torsional Buckling Factor',
            'H_to_L_ratio': 'Height to Length Ratio',
            'Do_to_H_ratio': 'Opening to Height Ratio',
            'opening_ratio': 'Opening Size Ratio',
            'web_slenderness': 'Web Slenderness Ratio',
            'yield_ratio': 'Yield to Ultimate Strength Ratio'
        }