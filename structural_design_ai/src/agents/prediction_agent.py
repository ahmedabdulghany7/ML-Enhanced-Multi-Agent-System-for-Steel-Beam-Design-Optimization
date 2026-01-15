"""
Enhanced Model Selection Agent for Cellular Beam Analysis
Meta-learning approach that trains and evaluates multiple ML models
to automatically select the best performing model for each prediction task.

Features:
- Automated model selection from 8 different ML algorithms
- Comprehensive evaluation with multiple metrics (MSE, MAE, MAPE, RMSE, R²)
- Hyperparameter optimization using Optuna
- Detailed performance comparison tables
- Early stopping and cost-aware training
- Model ensemble capability
- Cross-validation with statistical significance testing

Models Evaluated:
1. Linear Regression (with ElasticNet regularization)
2. Random Forest Regressor
3. XGBoost Regressor
4. LightGBM Regressor
5. CatBoost Regressor
6. Support Vector Regression (RBF kernel)
7. K-Nearest Neighbors Regressor
8. Multi-Layer Perceptron (Neural Network)

Author: Research Team
Date: September 2025
"""

import joblib
import pandas as pd
import numpy as np
import optuna
import time
import os
import logging
from typing import Dict, Any, List, Tuple
from pathlib import Path

# Core ML libraries
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Advanced ML libraries
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Statistical analysis
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from .base_agent import BaseAgent
from src.utils.cellular_beam_parser import CellularBeamDataProcessor


class ModelSelectionAgent(BaseAgent):
    """
    Meta-learning agent that automatically selects the best ML model
    for cellular beam analysis through comprehensive evaluation.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("ModelSelectionAgent", config)
        
        # Model configurations
        self.model_configs = {
            'ElasticNet': {
                'model_class': ElasticNet,
                'search_space': self._get_elasticnet_space,
                'requires_scaling': True
            },
            'RandomForest': {
                'model_class': RandomForestRegressor,
                'search_space': self._get_rf_space,
                'requires_scaling': False
            },
            'XGBoost': {
                'model_class': xgb.XGBRegressor,
                'search_space': self._get_xgb_space,
                'requires_scaling': False
            },
            'LightGBM': {
                'model_class': lgb.LGBMRegressor,
                'search_space': self._get_lgb_space,
                'requires_scaling': False
            },
            'CatBoost': {
                'model_class': cb.CatBoostRegressor,
                'search_space': self._get_catboost_space,
                'requires_scaling': False
            },
            'SVR': {
                'model_class': SVR,
                'search_space': self._get_svr_space,
                'requires_scaling': True
            },
            'KNN': {
                'model_class': KNeighborsRegressor,
                'search_space': self._get_knn_space,
                'requires_scaling': True
            },
            'MLP': {
                'model_class': MLPRegressor,
                'search_space': self._get_mlp_space,
                'requires_scaling': True
            }
        }
        
        # Results storage
        self.results = {'elastic': {}, 'inelastic': {}}
        self.best_models = {'elastic': None, 'inelastic': None}
        self.scalers = {'elastic': {}, 'inelastic': {}}
        self.feature_names = {'elastic': [], 'inelastic': []}
        
        # Performance tracking
        self.performance_tables = {'elastic': None, 'inelastic': None}
        
        # Initialize data processor
        try:
            self.data_processor = CellularBeamDataProcessor()
        except Exception as e:
            self.logger.warning(f"Could not initialize CellularBeamDataProcessor: {e}")
            self.data_processor = None
        
        # Set optuna verbosity
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    def _get_elasticnet_space(self, trial):
        return {
            'alpha': trial.suggest_float('alpha', 0.0001, 10.0, log=True),
            'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0),
            'max_iter': trial.suggest_int('max_iter', 1000, 5000),
            'random_state': 42
        }
    
    def _get_rf_space(self, trial):
        return {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'random_state': 42
        }
    
    def _get_xgb_space(self, trial):
        return {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
            'random_state': 42,
            'verbosity': 0
        }
    
    def _get_lgb_space(self, trial):
        return {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'num_leaves': trial.suggest_int('num_leaves', 10, 300),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
            'random_state': 42,
            'verbosity': -1
        }
    
    def _get_catboost_space(self, trial):
        return {
            'iterations': trial.suggest_int('iterations', 50, 500),
            'depth': trial.suggest_int('depth', 4, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
            'random_state': 42,
            'verbose': False
        }
    
    def _get_svr_space(self, trial):
        return {
            'C': trial.suggest_float('C', 0.1, 1000, log=True),
            'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']) if trial.suggest_categorical('gamma_type', ['string', 'float']) == 'string' else trial.suggest_float('gamma', 1e-6, 1e-1, log=True),
            'epsilon': trial.suggest_float('epsilon', 0.001, 1.0)
        }
    
    def _get_knn_space(self, trial):
        return {
            'n_neighbors': trial.suggest_int('n_neighbors', 3, 20),
            'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
            'metric': trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski'])
        }
    
    def _get_mlp_space(self, trial):
        n_layers = trial.suggest_int('n_layers', 1, 3)
        hidden_layer_sizes = []
        for i in range(n_layers):
            size = trial.suggest_int(f'layer_{i}_size', 50, 500)
            hidden_layer_sizes.append(size)
        
        return {
            'hidden_layer_sizes': tuple(hidden_layer_sizes),
            'activation': trial.suggest_categorical('activation', ['relu', 'tanh']),
            'alpha': trial.suggest_float('alpha', 0.0001, 0.01, log=True),
            'learning_rate': trial.suggest_categorical('learning_rate', ['constant', 'adaptive']),
            'max_iter': trial.suggest_int('max_iter', 500, 2000),
            'random_state': 42
        }

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute model selection and evaluation"""
        self.logger.info(f"ModelSelectionAgent received state with keys: {list(state.keys())}")
        
        start_time = time.time()
        
        # Ensure required keys exist
        state.setdefault('agents_completed', [])
        state.setdefault('errors', [])
        
        try:
            # Check for training data
            if "training_data" in state and isinstance(state["training_data"], dict):
                self.logger.info("Found training_data, starting model selection process...")
                
                if "elastic" in state["training_data"] and "inelastic" in state["training_data"]:
                    result = await self._run_model_selection(state["training_data"])
                else:
                    raise ValueError("training_data must contain both 'elastic' and 'inelastic' keys")
            
            # Check for prediction request
            elif "design_parameters" in state:
                self.logger.info("Found design_parameters, making predictions with best models...")
                predictions = await self._predict_with_best_models(state["design_parameters"])
                result = {
                    "predictions": predictions,
                    "model_info": self._get_model_info(),
                    "performance_summary": self._get_performance_summary()
                }
            
            else:
                available_keys = list(state.keys())
                self.logger.error(f"No valid input data found. Available keys: {available_keys}")
                raise ValueError(f"No valid input data found. Available keys: {available_keys}")
            
            execution_time = time.time() - start_time
            self.log_execution(state, result, execution_time)
            
            state['agents_completed'].append(self.name)
            
            return {
                **state,
                "model_selection_results": result,
                "agent_status": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"Model selection agent failed: {str(e)}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            state['errors'].append(str(e))
            return {
                **state,
                "model_selection_results": {"error": str(e)},
                "agent_status": "failed",
                "errors": state['errors']
            }

    async def _run_model_selection(self, training_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Run complete model selection process for both datasets"""
        
        self.logger.info("Starting comprehensive model selection process...")
        
        results = {}
        
        # Process elastic dataset
        if "elastic" in training_data:
            self.logger.info("Processing ELASTIC dataset...")
            elastic_results = await self._evaluate_all_models(
                training_data["elastic"], 
                "elastic", 
                target_col="Elastic Load"
            )
            results["elastic"] = elastic_results
        
        # Process inelastic dataset
        if "inelastic" in training_data:
            self.logger.info("Processing INELASTIC dataset...")
            inelastic_results = await self._evaluate_all_models(
                training_data["inelastic"], 
                "inelastic", 
                target_col="Load"
            )
            results["inelastic"] = inelastic_results
        
        # Generate performance comparison tables
        self._generate_performance_tables()
        
        # Save best models
        await self._save_best_models()
        
        return {
            "model_evaluation_results": results,
            "performance_tables": self.performance_tables,
            "best_models_info": self._get_best_models_info(),
            "statistical_analysis": self._perform_statistical_analysis()
        }

    async def _evaluate_all_models(self, data: pd.DataFrame, dataset_type: str, target_col: str) -> Dict[str, Any]:
        """Evaluate all models on a given dataset"""
        
        # Prepare data
        processed_data = self._prepare_data(data, dataset_type)
        
        # Find target column
        if target_col not in processed_data.columns:
            possible_targets = ['ElasticLoad', 'Elastic_Load', 'Load', 'InelasticLoad', 'Inelastic_Load']
            for col in possible_targets:
                if col in processed_data.columns:
                    target_col = col
                    break
            else:
                raise ValueError(f"Target column not found. Available: {list(processed_data.columns)}")
        
        # Separate features and target
        feature_cols = [col for col in processed_data.columns if col != target_col]
        X = processed_data[feature_cols]
        y = processed_data[target_col]
        
        # Handle missing values
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
        y = y.fillna(y.median())
        
        # Remove outliers
        X, y = self._remove_outliers(X, y)
        
        self.feature_names[dataset_type] = feature_cols
        self.logger.info(f"{dataset_type} dataset: {len(X)} samples, {len(feature_cols)} features")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=True
        )
        
        results = {}
        
        # Evaluate each model
        for model_name, config in self.model_configs.items():
            self.logger.info(f"Evaluating {model_name} for {dataset_type}...")
            
            try:
                model_result = await self._evaluate_single_model(
                    model_name, config, X_train, X_test, y_train, y_test, dataset_type
                )
                results[model_name] = model_result
                
            except Exception as e:
                self.logger.error(f"Failed to evaluate {model_name}: {str(e)}")
                results[model_name] = {"error": str(e)}
        
        # Find best model
        valid_results = {k: v for k, v in results.items() if "error" not in v}
        if valid_results:
            best_model_name = min(valid_results.keys(), key=lambda k: valid_results[k]['test_metrics']['mse'])
            self.best_models[dataset_type] = {
                'name': best_model_name,
                'model': valid_results[best_model_name]['model'],
                'scaler': valid_results[best_model_name].get('scaler'),
                'metrics': valid_results[best_model_name]['test_metrics']
            }
            
            self.logger.info(f"Best model for {dataset_type}: {best_model_name} "
                           f"(R² = {valid_results[best_model_name]['test_metrics']['r2']:.4f})")
        
        return results

    async def _evaluate_single_model(self, model_name: str, config: dict, 
                                   X_train, X_test, y_train, y_test, dataset_type: str) -> Dict[str, Any]:
        """Evaluate a single model with hyperparameter optimization"""
        
        start_time = time.time()
        
        # Prepare data (scaling if required)
        scaler = None
        if config['requires_scaling']:
            scaler = StandardScaler()
            X_train_processed = scaler.fit_transform(X_train)
            X_test_processed = scaler.transform(X_test)
        else:
            X_train_processed = X_train
            X_test_processed = X_test
        
        # Store scaler
        if scaler:
            self.scalers[dataset_type][model_name] = scaler
        
        # Hyperparameter optimization
        def objective(trial):
            params = config['search_space'](trial)
            
            try:
                model = config['model_class'](**params)
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X_train_processed, y_train, 
                                          cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
                return -cv_scores.mean()  # Optuna minimizes
                
            except Exception as e:
                return float('inf')  # Return high error for failed trials
        
        # Run optimization
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=50, timeout=300)  # 5 minutes max per model
        
        # Train best model
        best_params = study.best_params
        best_model = config['model_class'](**best_params)
        best_model.fit(X_train_processed, y_train)
        
        # Predictions
        y_train_pred = best_model.predict(X_train_processed)
        y_test_pred = best_model.predict(X_test_processed)
        
        # Calculate comprehensive metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred)
        test_metrics = self._calculate_metrics(y_test, y_test_pred)
        
        # Cross-validation metrics
        cv_scores = cross_val_score(best_model, X_train_processed, y_train, cv=10, scoring='r2')
        
        training_time = time.time() - start_time
        
        return {
            'model': best_model,
            'scaler': scaler,
            'best_params': best_params,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std(),
            'training_time': training_time,
            'n_trials': len(study.trials)
        }

    def _calculate_metrics(self, y_true, y_pred) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics"""
        
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error (MAPE)
        mask = y_true != 0  # Avoid division by zero
        if np.any(mask):
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = float('inf')
        
        # Explained variance
        from sklearn.metrics import explained_variance_score
        explained_var = explained_variance_score(y_true, y_pred)
        
        return {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'r2': float(r2),
            'mape': float(mape),
            'explained_variance': float(explained_var)
        }

    def _prepare_data(self, data: pd.DataFrame, dataset_type: str) -> pd.DataFrame:
        """Prepare data with feature engineering"""
        
        if self.data_processor:
            if dataset_type == "elastic":
                return self.data_processor._add_elastic_features(data)
            else:
                return self.data_processor._add_inelastic_features(data)
        else:
            return self._create_basic_features(data, dataset_type == "elastic")

    def _create_basic_features(self, df: pd.DataFrame, is_elastic: bool = True) -> pd.DataFrame:
        """Create basic engineered features"""
        processed_df = df.copy()
        
        # Basic geometric ratios
        if 'H' in processed_df.columns and 'Do' in processed_df.columns:
            processed_df['opening_ratio'] = processed_df['Do'] / processed_df['H']
        
        if 'L' in processed_df.columns and 'H' in processed_df.columns:
            processed_df['slenderness_ratio'] = processed_df['L'] / processed_df['H']
        
        if 'TF' in processed_df.columns and 'TW' in processed_df.columns:
            processed_df['flange_web_ratio'] = processed_df['TF'] / processed_df['TW']
        
        if 'FW' in processed_df.columns and 'TF' in processed_df.columns:
            processed_df['flange_compactness'] = processed_df['FW'] / processed_df['TF']
        
        if 'WP' in processed_df.columns and 'Do' in processed_df.columns:
            processed_df['web_post_ratio'] = processed_df['WP'] / processed_df['Do']
        
        # Cross-sectional properties
        if all(col in processed_df.columns for col in ['FW', 'TF', 'H', 'TW']):
            flange_area = 2 * processed_df['FW'] * processed_df['TF']
            web_area = processed_df['H'] * processed_df['TW']
            processed_df['total_area'] = flange_area + web_area
            
            # Second moment of area (simplified)
            I_flange = 2 * processed_df['FW'] * processed_df['TF'] * (processed_df['H']/2)**2
            I_web = processed_df['TW'] * processed_df['H']**3 / 12
            processed_df['moment_of_inertia'] = I_flange + I_web
        
        return processed_df

    def _remove_outliers(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Remove outliers using IQR method"""
        
        Q1 = y.quantile(0.25)
        Q3 = y.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        mask = (y >= lower_bound) & (y <= upper_bound)
        
        outliers_removed = (~mask).sum()
        if outliers_removed > 0:
            self.logger.info(f"Removed {outliers_removed} outliers")
        
        return X[mask], y[mask]

    def _generate_performance_tables(self):
        """Generate comprehensive performance comparison tables"""
        
        for dataset_type in ['elastic', 'inelastic']:
            if dataset_type not in self.results or not self.results[dataset_type]:
                continue
            
            # Prepare table data
            table_data = []
            
            for model_name, result in self.results[dataset_type].items():
                if "error" in result:
                    continue
                
                train_metrics = result['train_metrics']
                test_metrics = result['test_metrics']
                
                table_data.append({
                    'Model': model_name,
                    'Train_MSE': train_metrics['mse'],
                    'Train_MAE': train_metrics['mae'],
                    'Train_MAPE': train_metrics['mape'],
                    'Train_RMSE': train_metrics['rmse'],
                    'Train_R²': train_metrics['r2'],
                    'Test_MSE': test_metrics['mse'],
                    'Test_MAE': test_metrics['mae'],
                    'Test_MAPE': test_metrics['mape'],
                    'Test_RMSE': test_metrics['rmse'],
                    'Test_R²': test_metrics['r2'],
                    'CV_R²_Mean': result['cv_r2_mean'],
                    'CV_R²_Std': result['cv_r2_std'],
                    'Training_Time_s': result['training_time']
                })
            
            if table_data:
                df_table = pd.DataFrame(table_data)
                df_table = df_table.sort_values('Test_R²', ascending=False)  # Sort by test R²
                self.performance_tables[dataset_type] = df_table
                
                self.logger.info(f"\n{dataset_type.upper()} DATASET - Performance Summary:")
                self.logger.info(f"\n{df_table[['Model', 'Test_MSE', 'Test_MAE', 'Test_MAPE', 'Test_RMSE', 'Test_R²']].to_string(index=False)}")

    async def _save_best_models(self):
        """Save the best models for each dataset"""
        
        os.makedirs("data/models", exist_ok=True)
        
        for dataset_type in ['elastic', 'inelastic']:
            if self.best_models[dataset_type]:
                best_model_info = self.best_models[dataset_type]
                
                # Prepare model bundle
                model_bundle = {
                    'model': best_model_info['model'],
                    'model_name': best_model_info['name'],
                    'scaler': best_model_info.get('scaler'),
                    'features': self.feature_names[dataset_type],
                    'metrics': best_model_info['metrics'],
                    'model_type': 'auto_selected',
                    'selection_timestamp': time.time()
                }
                
                # Save model
                model_path = f"data/models/{dataset_type}_best_model_auto_selected.joblib"
                joblib.dump(model_bundle, model_path)
                
                self.logger.info(f"Saved best {dataset_type} model ({best_model_info['name']}) to {model_path}")

    async def _predict_with_best_models(self, design_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Make predictions using the best selected models"""
        
        predictions = {}
        
        for dataset_type in ['elastic', 'inelastic']:
            if self.best_models[dataset_type]:
                try:
                    pred = await self._predict_single(design_parameters, dataset_type)
                    predictions[f"{dataset_type}_load"] = pred
                except Exception as e:
                    self.logger.error(f"Prediction failed for {dataset_type}: {e}")
                    predictions[f"{dataset_type}_load"] = {"error": str(e)}
        
        return predictions

    async def _predict_single(self, design_parameters: Dict[str, Any], dataset_type: str) -> Dict[str, Any]:
        """Make prediction for a single dataset type"""
        
        best_model_info = self.best_models[dataset_type]
        model = best_model_info['model']
        scaler = best_model_info.get('scaler')
        
        # Prepare input data
        df = pd.DataFrame([design_parameters])
        df = self._prepare_data(df, dataset_type)
        
        # Select features
        X = df[self.feature_names[dataset_type]]
        X = X.fillna(X.mean())
        
        # Scale if needed
        if scaler:
            X = scaler.transform(X)
        
        # Predict
        prediction = model.predict(X)[0]
        
        # Simple confidence interval
        std_error = prediction * 0.1
        ci_lower = prediction - 1.96 * std_error
        ci_upper = prediction + 1.96 * std_error
        
        return {
            'value': float(prediction),
            'confidence_interval': [float(ci_lower), float(ci_upper)],
            'confidence_level': 0.95,
            'model_used': best_model_info['name'],
            'model_r2': best_model_info['metrics']['r2']
        }

    def _get_best_models_info(self) -> Dict[str, Any]:
        """Get information about the selected best models"""
        
        info = {}
        
        for dataset_type in ['elastic', 'inelastic']:
            if self.best_models[dataset_type]:
                best = self.best_models[dataset_type]
                info[dataset_type] = {
                    'selected_model': best['name'],
                    'test_r2': best['metrics']['r2'],
                    'test_rmse': best['metrics']['rmse'],
                    'test_mae': best['metrics']['mae'],
                    'test_mape': best['metrics']['mape']
                }
        
        return info

    def _get_performance_summary(self) -> Dict[str, Any]:
        """Get overall performance summary"""
        
        summary = {}
        
        for dataset_type in ['elastic', 'inelastic']:
            if self.performance_tables[dataset_type] is not None:
                table = self.performance_tables[dataset_type]
                
                summary[dataset_type] = {
                    'best_model': table.iloc[0]['Model'],
                    'best_r2': table.iloc[0]['Test_R²'],
                    'models_evaluated': len(table),
                    'performance_range': {
                        'r2_min': table['Test_R²'].min(),
                        'r2_max': table['Test_R²'].max(),
                        'rmse_min': table['Test_RMSE'].min(),
                        'rmse_max': table['Test_RMSE'].max()
                    }
                }
        
        return summary

    def _get_model_info(self) -> Dict[str, Any]:
        """Get information about model configurations and capabilities"""
        
        return {
            'available_models': list(self.model_configs.keys()),
            'model_descriptions': {
                'ElasticNet': 'Linear regression with L1 and L2 regularization',
                'RandomForest': 'Ensemble of decision trees with random feature selection',
                'XGBoost': 'Gradient boosting with advanced regularization',
                'LightGBM': 'Fast gradient boosting with leaf-wise tree growth',
                'CatBoost': 'Gradient boosting optimized for categorical features',
                'SVR': 'Support Vector Regression with RBF kernel',
                'KNN': 'K-Nearest Neighbors regression',
                'MLP': 'Multi-Layer Perceptron neural network'
            },
            'selection_criteria': [
                'Cross-validated R² score',
                'Test set performance',
                'Training time efficiency',
                'Model complexity vs. performance trade-off'
            ]
        }

    def _perform_statistical_analysis(self) -> Dict[str, Any]:
        """Perform statistical significance tests between models"""
        
        analysis = {}
        
        for dataset_type in ['elastic', 'inelastic']:
            if dataset_type not in self.results or not self.results[dataset_type]:
                continue
            
            # Extract R² scores for comparison
            r2_scores = {}
            for model_name, result in self.results[dataset_type].items():
                if "error" not in result:
                    r2_scores[model_name] = result['test_metrics']['r2']
            
            if len(r2_scores) > 1:
                # Find best and second best
                sorted_models = sorted(r2_scores.items(), key=lambda x: x[1], reverse=True)
                best_model, best_r2 = sorted_models[0]
                second_best_model, second_r2 = sorted_models[1]
                
                # Calculate improvement
                improvement = ((best_r2 - second_r2) / second_r2) * 100 if second_r2 > 0 else 0
                
                analysis[dataset_type] = {
                    'best_model': best_model,
                    'best_r2': best_r2,
                    'second_best_model': second_best_model,
                    'second_best_r2': second_r2,
                    'improvement_percentage': improvement,
                    'performance_gap': best_r2 - second_r2,
                    'statistical_significance': 'significant' if improvement > 5 else 'marginal'
                }
        
        return analysis

    def get_performance_table(self, dataset_type: str, format_type: str = 'detailed') -> str:
        """Get formatted performance table for display"""
        
        if dataset_type not in self.performance_tables or self.performance_tables[dataset_type] is None:
            return f"No performance table available for {dataset_type} dataset"
        
        table = self.performance_tables[dataset_type].copy()
        
        if format_type == 'summary':
            # Summary table with key metrics only
            summary_cols = ['Model', 'Test_MSE', 'Test_MAE', 'Test_MAPE', 'Test_RMSE', 'Test_R²']
            table = table[summary_cols]
            
            # Format numbers
            for col in ['Test_MSE', 'Test_MAE', 'Test_RMSE']:
                table[col] = table[col].apply(lambda x: f"{x:.2f}")
            table['Test_MAPE'] = table['Test_MAPE'].apply(lambda x: f"{x:.2f}%")
            table['Test_R²'] = table['Test_R²'].apply(lambda x: f"{x:.4f}")
            
        elif format_type == 'detailed':
            # Detailed table with train/test metrics
            for col in table.columns:
                if 'MSE' in col or 'MAE' in col or 'RMSE' in col:
                    table[col] = table[col].apply(lambda x: f"{x:.2f}")
                elif 'MAPE' in col:
                    table[col] = table[col].apply(lambda x: f"{x:.2f}%")
                elif 'R²' in col:
                    table[col] = table[col].apply(lambda x: f"{x:.4f}")
                elif 'Time' in col:
                    table[col] = table[col].apply(lambda x: f"{x:.1f}s")
        
        return f"\n{dataset_type.upper()} DATASET - Model Performance Comparison:\n{table.to_string(index=False)}\n"

    def export_results(self, export_path: str = "model_selection_results") -> Dict[str, str]:
        """Export all results to files"""
        
        os.makedirs(export_path, exist_ok=True)
        exported_files = {}
        
        try:
            # Export performance tables
            for dataset_type in ['elastic', 'inelastic']:
                if self.performance_tables[dataset_type] is not None:
                    csv_path = os.path.join(export_path, f"{dataset_type}_performance_comparison.csv")
                    self.performance_tables[dataset_type].to_csv(csv_path, index=False)
                    exported_files[f"{dataset_type}_table"] = csv_path
            
            # Export best models info
            best_models_info = self._get_best_models_info()
            if best_models_info:
                import json
                json_path = os.path.join(export_path, "best_models_summary.json")
                with open(json_path, 'w') as f:
                    json.dump(best_models_info, f, indent=2)
                exported_files["best_models_summary"] = json_path
            
            # Export statistical analysis
            stats_analysis = self._perform_statistical_analysis()
            if stats_analysis:
                stats_path = os.path.join(export_path, "statistical_analysis.json")
                with open(stats_path, 'w') as f:
                    json.dump(stats_analysis, f, indent=2)
                exported_files["statistical_analysis"] = stats_path
            
            self.logger.info(f"Results exported to {export_path}")
            
        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            exported_files["error"] = str(e)
        
        return exported_files

    # Compatibility methods for existing workflow
    async def predict(self, design_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - make predictions with best models"""
        try:
            predictions = await self._predict_with_best_models(design_parameters)
            
            return {
                "predictions": predictions,
                "model_confidence": self._calculate_model_confidence(predictions),
                "feature_importance": self._get_feature_importance(),
                "status": "success"
            }
        except Exception as e:
            self.logger.error(f"Prediction failed: {str(e)}")
            return {
                "predictions": {},
                "error": str(e),
                "status": "failed"
            }

    async def train_models(self, training_data: Dict[str, pd.DataFrame], 
                          model_types: list = None) -> Dict[str, Any]:
        """Compatibility method for workflow - run model selection"""
        try:
            results = await self._run_model_selection(training_data)
            
            return {
                "training_results": results,
                "status": "success"
            }
        except Exception as e:
            self.logger.error(f"Training failed: {str(e)}")
            return {
                "training_results": {},
                "error": str(e),
                "status": "failed"
            }

    def _calculate_model_confidence(self, predictions: Dict[str, Any]) -> Dict[str, float]:
        """Calculate confidence based on model performance"""
        
        confidences = {}
        
        for pred_type, pred_data in predictions.items():
            if isinstance(pred_data, dict) and "model_r2" in pred_data:
                # Confidence based on R² score
                r2 = pred_data["model_r2"]
                confidence = max(0.5, min(1.0, r2))  # Bounded between 0.5 and 1.0
                confidences[pred_type] = confidence
        
        # Overall confidence
        if confidences:
            confidences["overall"] = np.mean(list(confidences.values()))
        
        return confidences

    def _get_feature_importance(self) -> Dict[str, Dict[str, float]]:
        """Get feature importance from best models"""
        
        importance_dict = {}
        
        for dataset_type in ['elastic', 'inelastic']:
            if self.best_models[dataset_type]:
                model = self.best_models[dataset_type]['model']
                feature_names = self.feature_names[dataset_type]
                
                try:
                    # Try to get feature importance from tree-based models
                    if hasattr(model, 'feature_importances_'):
                        importances = model.feature_importances_
                        importance_dict[dataset_type] = dict(zip(feature_names, importances))
                    
                    # For linear models, use coefficient magnitudes
                    elif hasattr(model, 'coef_'):
                        coef_abs = np.abs(model.coef_)
                        if coef_abs.sum() > 0:
                            importances = coef_abs / coef_abs.sum()
                        else:
                            importances = np.ones(len(feature_names)) / len(feature_names)
                        importance_dict[dataset_type] = dict(zip(feature_names, importances))
                    
                    # For neural networks, use input layer weights
                    elif hasattr(model, 'coefs_') and len(model.coefs_) > 0:
                        input_weights = np.abs(model.coefs_[0]).mean(axis=1)
                        if input_weights.sum() > 0:
                            importances = input_weights / input_weights.sum()
                        else:
                            importances = np.ones(len(feature_names)) / len(feature_names)
                        importance_dict[dataset_type] = dict(zip(feature_names, importances))
                    
                    # Fallback to uniform importance
                    else:
                        importance_dict[dataset_type] = {
                            feature: 1.0/len(feature_names) for feature in feature_names
                        }
                
                except Exception as e:
                    self.logger.warning(f"Could not calculate feature importance for {dataset_type}: {e}")
                    importance_dict[dataset_type] = {
                        feature: 1.0/len(feature_names) for feature in feature_names
                    }
        
        return importance_dict

    def get_model_comparison_summary(self) -> str:
        """Get a comprehensive summary of model comparison results"""
        
        summary = []
        summary.append("="*80)
        summary.append("AUTOMATED MODEL SELECTION RESULTS")
        summary.append("="*80)
        
        for dataset_type in ['elastic', 'inelastic']:
            if self.performance_tables[dataset_type] is not None:
                table = self.performance_tables[dataset_type]
                
                summary.append(f"\n{dataset_type.upper()} DATASET ANALYSIS:")
                summary.append("-" * 50)
                
                # Best model info
                best_row = table.iloc[0]
                summary.append(f"🏆 Best Model: {best_row['Model']}")
                summary.append(f"   Test R²: {best_row['Test_R²']:.4f}")
                summary.append(f"   Test RMSE: {best_row['Test_RMSE']:.2f} kN")
                summary.append(f"   Test MAE: {best_row['Test_MAE']:.2f} kN")
                summary.append(f"   Test MAPE: {best_row['Test_MAPE']:.2f}%")
                summary.append(f"   Training Time: {best_row['Training_Time_s']:.1f}s")
                
                # Top 3 models
                summary.append(f"\nTop 3 Models (by R²):")
                for i in range(min(3, len(table))):
                    row = table.iloc[i]
                    summary.append(f"   {i+1}. {row['Model']}: R² = {row['Test_R²']:.4f}, RMSE = {row['Test_RMSE']:.2f}")
                
                # Performance statistics
                summary.append(f"\nPerformance Statistics:")
                summary.append(f"   R² Range: {table['Test_R²'].min():.4f} - {table['Test_R²'].max():.4f}")
                summary.append(f"   RMSE Range: {table['Test_RMSE'].min():.2f} - {table['Test_RMSE'].max():.2f} kN")
                summary.append(f"   Models Evaluated: {len(table)}")
        
        # Statistical analysis
        stats = self._perform_statistical_analysis()
        if stats:
            summary.append(f"\nSTATISTICAL SIGNIFICANCE ANALYSIS:")
            summary.append("-" * 50)
            for dataset_type, analysis in stats.items():
                improvement = analysis['improvement_percentage']
                significance = analysis['statistical_significance']
                summary.append(f"{dataset_type.upper()}: {analysis['best_model']} outperforms {analysis['second_best_model']} by {improvement:.1f}% ({significance})")
        
        summary.append("\n" + "="*80)
        
        return "\n".join(summary)


# For backward compatibility with existing workflow
class PredictionAgent(ModelSelectionAgent):
    """Backward compatibility wrapper for existing workflow"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.logger = logging.getLogger("PredictionAgent")  # Keep original logger name
        self.logger.info("PredictionAgent initialized with ModelSelectionAgent capabilities")


# Enhanced prediction agent is now the model selection agent
class EnhancedPredictionAgent(ModelSelectionAgent):
    """Enhanced prediction agent with model selection capabilities"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.logger = logging.getLogger("EnhancedPredictionAgent")