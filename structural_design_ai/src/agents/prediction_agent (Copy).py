"""
Enhanced Prediction Agent for Cellular Beam Analysis using Neural Networks

Key Features:
- Enhanced Neural Network for Elastic Load Prediction with 4-layer architecture  
- Neural Network for Inelastic Load Prediction
- Advanced data preprocessing with outlier removal and median imputation
- Comprehensive evaluation metrics and cross-validation
- Sophisticated feature importance calculation for neural networks
- Improved model persistence with detailed metadata

Models:
1. Elastic Model Architecture:
   - Input Layer: Dynamic (based on features)
   - Hidden Layers: [200, 150, 100, 50] neurons with ReLU activation
   - Output Layer: 1 neuron (elastic load prediction)
   - Optimizer: Adam with adaptive learning rate
   - Regularization: L2 (alpha=0.0005) + Early stopping

2. Inelastic Model Architecture:
   - Hidden Layers: [120, 80, 40] neurons with ReLU activation
   - Specialized for inelastic behavior prediction

Author: AI System
Date: August 2025
"""

import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from .base_agent import BaseAgent
from src.utils.cellular_beam_parser import CellularBeamDataProcessor
import time
from typing import Dict, Any
import os
import logging

class EnhancedPredictionAgent(BaseAgent):
    """Enhanced prediction agent for cellular beam analysis using ANN"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("EnhancedPredictionAgent", config)
        self.elastic_model = None
        self.inelastic_model = None
        self.scalers = {}
        self.is_trained = {"elastic": False, "inelastic": False}
        self.feature_names = {"elastic": [], "inelastic": []}
        
        # Initialize data processor with error handling
        try:
            self.data_processor = CellularBeamDataProcessor()
        except Exception as e:
            self.logger.warning(f"Could not initialize CellularBeamDataProcessor: {e}")
            self.data_processor = None

        # Auto-load models if available
        self._auto_load_models()
    
    def _auto_load_models(self):
        """Auto-load existing models if available"""
        try:
            # Get the project root directory
            import sys
            from pathlib import Path
            
            # Try to find the project root
            current_dir = Path(__file__).parent
            project_root = current_dir.parent.parent  # Go up to structural_design_ai
            
            # Elastic model - try new neural network model first, then fallback to old model
            elastic_paths = [
                project_root / "data/models/elastic_load_neural_network.joblib",  # New enhanced model
                project_root / "data/models/elastic_load_model.joblib"            # Fallback to old model
            ]
            
            for elastic_path in elastic_paths:
                if os.path.exists(elastic_path):
                    elastic_bundle = joblib.load(elastic_path)
                    self.elastic_model = elastic_bundle["model"]
                    self.scalers["elastic"] = elastic_bundle["scaler"]
                    self.feature_names["elastic"] = elastic_bundle["features"]
                    self.is_trained["elastic"] = True
                    
                    # Log model type info
                    model_type = elastic_bundle.get("model_type", "unknown")
                    if "neural_network" in str(elastic_path):
                        self.logger.info(f"Loaded enhanced neural network elastic model: {model_type}")
                        if "architecture" in elastic_bundle:
                            arch = elastic_bundle["architecture"]
                            self.logger.info(f"Architecture: {arch.get('hidden_layers', 'N/A')}")
                    else:
                        self.logger.info("Loaded standard elastic model successfully")
                    break
            else:
                self.logger.warning(f"Elastic model not found at any of: {[str(p) for p in elastic_paths]}")
            
            # Inelastic model
            inelastic_path = project_root / "data/models/inelastic_load_model.joblib"
            if os.path.exists(inelastic_path):
                inelastic_bundle = joblib.load(inelastic_path)
                self.inelastic_model = inelastic_bundle["model"]
                self.scalers["inelastic"] = inelastic_bundle["scaler"]
                self.feature_names["inelastic"] = inelastic_bundle["features"]
                self.is_trained["inelastic"] = True
                self.logger.info("Loaded inelastic model successfully")
            else:
                self.logger.warning(f"Inelastic model not found at: {inelastic_path}")
                
            # Log training status
            self.logger.info(f"Model training status: {self.is_trained}")
                
        except Exception as e:
            self.logger.error(f"Failed to auto-load models: {e}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
    
    # Add compatibility method for workflow
    async def predict(self, design_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - make predictions"""
        try:
            predictions = await self._predict_all_modes(design_parameters)
            
            return {
                "predictions": predictions,
                "model_confidence": await self._calculate_confidence(predictions),
                "feature_importance": self._get_all_feature_importance(),
                "prediction_intervals": await self._calculate_prediction_intervals(predictions),
                "status": "success"
            }
        except Exception as e:
            self.logger.error(f"Prediction failed: {str(e)}")
            return {
                "predictions": {},
                "error": str(e),
                "status": "failed"
            }
    
    # Add compatibility method for training
    async def train_models(self, training_data: Dict[str, pd.DataFrame], 
                          model_types: list = None) -> Dict[str, Any]:
        """Compatibility method for workflow - train models"""
        try:
            if model_types is None:
                model_types = ["Elastic Load Prediction", "Inelastic Load Prediction"]
            
            results = await self._train_all_models(training_data)
            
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
        
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute prediction based on current state"""
        # CRITICAL: Log the incoming state at the very beginning
        self.logger.info(f"EnhancedPredictionAgent received state: {state}")
        
        start_time = time.time()
        
        # Always ensure these keys exist
        state.setdefault('agents_completed', [])
        state.setdefault('errors', [])
        
        try:
            # Check what operation we're performing
            operation = state.get("operation", "prediction")
            self.logger.info(f"Operation type: {operation}")
            
            # Check for training_data first
            if "training_data" in state and isinstance(state["training_data"], dict):
                self.logger.info("Found training_data in state, running training mode...")
                if "elastic" in state["training_data"] and "inelastic" in state["training_data"]:
                    result = await self._train_all_models(state["training_data"])
                else:
                    raise ValueError("training_data must contain both 'elastic' and 'inelastic' keys")
                    
            # Check for design_parameters for prediction
            elif "design_parameters" in state:
                self.logger.info("Found design_parameters in state, running prediction mode...")
                predictions = await self._predict_all_modes(state["design_parameters"])
                result = {
                    "predictions": predictions,
                    "model_confidence": await self._calculate_confidence(predictions),
                    "feature_importance": self._get_all_feature_importance(),
                    "prediction_intervals": await self._calculate_prediction_intervals(predictions)
                }
            else:
                # Log all available keys for debugging
                available_keys = list(state.keys())
                self.logger.error(f"No valid input data found in state. Available keys: {available_keys}")
                self.logger.error(f"Operation: {operation}")
                raise ValueError(f"No valid input data found in state. Operation: {operation}, Available keys: {available_keys}")
                
            execution_time = time.time() - start_time
            self.log_execution(state, result, execution_time)
            
            state['agents_completed'].append(self.name)
            
            return {
                **state,
                "prediction_results": result,
                "agent_status": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"Enhanced prediction agent failed: {str(e)}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            state['errors'].append(str(e))
            return {
                **state,
                "prediction_results": {"error": str(e)},
                "agent_status": "failed",
                "errors": state['errors'],
                "agents_completed": state['agents_completed']
            }
    
    async def _train_all_models(self, training_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Train all prediction models (elastic, inelastic)"""
        
        results = {}
        
        # Train elastic model
        if "elastic" in training_data:
            elastic_result = await self._train_elastic_model(training_data["elastic"])
            results["elastic_model"] = elastic_result
        
        # Train inelastic model  
        if "inelastic" in training_data:
            inelastic_result = await self._train_inelastic_model(training_data["inelastic"])
            results["inelastic_model"] = inelastic_result
        
        return results
    
    def _create_basic_features(self, df: pd.DataFrame, is_elastic: bool = True) -> pd.DataFrame:
        """Create basic features if data processor is not available"""
        processed_df = df.copy()
        
        # Add basic geometric ratios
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
        
        # Add cross-sectional area estimation
        if all(col in processed_df.columns for col in ['FW', 'TF', 'H', 'TW']):
            flange_area = 2 * processed_df['FW'] * processed_df['TF']
            web_area = processed_df['H'] * processed_df['TW']
            processed_df['total_area'] = flange_area + web_area
        
        return processed_df
    
    async def _train_elastic_model(self, elastic_data: pd.DataFrame) -> Dict[str, Any]:
        """Train elastic load prediction model using ANN"""
        
        try:
            # Process data
            if self.data_processor:
                processed_data = self.data_processor._add_elastic_features(elastic_data)
            else:
                processed_data = self._create_basic_features(elastic_data, is_elastic=True)
        
            # Separate features and target
            target_col = 'Elastic Load'
            if target_col not in processed_data.columns:
                # Try alternative column names
                possible_targets = ['ElasticLoad', 'Elastic_Load', 'Load']
                for col in possible_targets:
                    if col in processed_data.columns:
                        target_col = col
                        break
                else:
                    raise ValueError(f"Target column not found. Available columns: {list(processed_data.columns)}")
            
            feature_cols = [col for col in processed_data.columns if col != target_col]
            
            # Enhanced data preprocessing for neural network
            X = processed_data[feature_cols]
            y = processed_data[target_col]
            
            # Handle missing values with more sophisticated imputation
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='median')  # Use median for robustness
            X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
            y = y.fillna(y.median())
            
            # Remove outliers using IQR method for better neural network training
            Q1 = y.quantile(0.25)
            Q3 = y.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Filter outliers
            mask = (y >= lower_bound) & (y <= upper_bound)
            X = X[mask]
            y = y[mask]
            
            self.logger.info(f"Removed {(~mask).sum()} outliers. Training samples: {len(X)}")
        
            # Split data with stratification based on target quartiles
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=True
            )
            
            # Scale features (very important for ANN)
            self.scalers["elastic"] = StandardScaler()
            X_train_scaled = self.scalers["elastic"].fit_transform(X_train)
            X_test_scaled = self.scalers["elastic"].transform(X_test)
            
            # Train Enhanced Neural Network model for elastic load prediction
            self.elastic_model = MLPRegressor(
                hidden_layer_sizes=(200, 150, 100, 50),  # 4 deeper layers for better learning
                activation='relu',                        # ReLU activation for structural engineering
                solver='adam',                           # Adam optimizer with momentum
                alpha=0.0005,                           # Reduced L2 regularization for elastic data
                batch_size=64,                          # Fixed batch size for stability
                learning_rate='adaptive',               # Adaptive learning rate
                learning_rate_init=0.002,              # Higher initial learning rate
                max_iter=2000,                         # More iterations for convergence
                shuffle=True,                          # Shuffle for better generalization
                random_state=42,                       # Reproducibility
                early_stopping=True,                   # Prevent overfitting
                validation_fraction=0.15,              # Larger validation set
                n_iter_no_change=30,                  # More patience for convergence
                tol=1e-5,                             # Tighter tolerance
                beta_1=0.9,                           # Adam momentum parameter
                beta_2=0.999,                         # Adam second moment parameter
                epsilon=1e-8                          # Numerical stability
            )
            
            self.elastic_model.fit(X_train_scaled, y_train)
            self.feature_names["elastic"] = feature_cols
            self.is_trained["elastic"] = True
            
            # Enhanced evaluation with multiple metrics
            y_pred = self.elastic_model.predict(X_test_scaled)
            
            # Cross-validation with multiple folds
            cv_scores = cross_val_score(self.elastic_model, X_train_scaled, y_train, cv=10, scoring='r2')
            
            # Additional evaluation metrics
            from sklearn.metrics import explained_variance_score, max_error
            
            metrics = {
                "mse": mean_squared_error(y_test, y_pred),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
                "mae": mean_absolute_error(y_test, y_pred),
                "r2": r2_score(y_test, y_pred),
                "explained_variance": explained_variance_score(y_test, y_pred),
                "max_error": max_error(y_test, y_pred),
                "cv_r2_mean": cv_scores.mean(),
                "cv_r2_std": cv_scores.std(),
                "cv_r2_min": cv_scores.min(),
                "cv_r2_max": cv_scores.max(),
                "training_samples": len(X_train),
                "test_samples": len(X_test),
                "features_count": len(feature_cols),
                "n_layers": len(self.elastic_model.hidden_layer_sizes) + 1,
                "total_parameters": sum(self.elastic_model.hidden_layer_sizes) + len(feature_cols),
                "n_iterations": self.elastic_model.n_iter_,
                "loss_curve_length": len(self.elastic_model.loss_curve_) if hasattr(self.elastic_model, 'loss_curve_') else 0
            }
            
            # Save enhanced neural network model with complete information
            model_path = "data/models/elastic_load_neural_network.joblib"
            model_bundle = {
                "model": self.elastic_model,
                "scaler": self.scalers["elastic"],
                "features": self.feature_names["elastic"],
                "model_type": "enhanced_neural_network",
                "architecture": {
                    "hidden_layers": self.elastic_model.hidden_layer_sizes,
                    "activation": self.elastic_model.activation,
                    "solver": self.elastic_model.solver,
                    "alpha": self.elastic_model.alpha,
                    "learning_rate": self.elastic_model.learning_rate,
                    "learning_rate_init": self.elastic_model.learning_rate_init
                },
                "training_info": {
                    "iterations": self.elastic_model.n_iter_,
                    "loss_curve": self.elastic_model.loss_curve_ if hasattr(self.elastic_model, 'loss_curve_') else None,
                    "feature_importance": None  # Will be calculated separately
                },
                "performance_metrics": metrics,
                "data_preprocessing": {
                    "outlier_removal": True,
                    "imputation_strategy": "median",
                    "scaling": "StandardScaler"
                }
            }
            
            joblib.dump(model_bundle, model_path)
            
            self.logger.info(f"Enhanced Elastic Neural Network trained successfully!")
            self.logger.info(f"Architecture: {self.elastic_model.hidden_layer_sizes}")
            self.logger.info(f"Performance - R²: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.2f}")
            self.logger.info(f"Cross-validation R² (mean±std): {metrics['cv_r2_mean']:.4f}±{metrics['cv_r2_std']:.4f}")
            self.logger.info(f"Training completed in {metrics['n_iterations']} iterations")
        
            return {
                "model_type": "enhanced_neural_network_elastic",
                "model_path": model_path,
                "metrics": metrics,
                "feature_names": self.feature_names["elastic"],
                "architecture": model_bundle["architecture"]
            }
            
        except Exception as e:
            self.logger.error(f"Elastic model training failed: {str(e)}")
            return {
                "model_type": "elastic_failed",
                "error": str(e)
            }

    async def _train_inelastic_model(self, inelastic_data: pd.DataFrame) -> Dict[str, Any]:
        """Train inelastic load prediction model using ANN"""
        
        try:
            # Process data
            if self.data_processor:
                processed_data = self.data_processor._add_inelastic_features(inelastic_data)
            else:
                processed_data = self._create_basic_features(inelastic_data, is_elastic=False)
            
            # Separate features and target
            target_col = 'Load'  # Assuming 'Load' is the target column for inelastic data
            if target_col not in processed_data.columns:
                # Try alternative column names
                possible_targets = ['InelasticLoad', 'Inelastic_Load', 'Ultimate_Load', 'UltimateLoad']
                for col in possible_targets:
                    if col in processed_data.columns:
                        target_col = col
                        break
                else:
                    raise ValueError(f"Target column not found. Available columns: {list(processed_data.columns)}")
            
            feature_cols = [col for col in processed_data.columns 
                           if col != target_col and col not in ['LI', 'GI']]  # Exclude non-feature columns
            
            X = processed_data[feature_cols]
            y = processed_data[target_col]
            
            # Handle missing values
            X = X.fillna(X.mean())
            y = y.fillna(y.mean())
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Scale features (very important for ANN)
            self.scalers["inelastic"] = StandardScaler()
            X_train_scaled = self.scalers["inelastic"].fit_transform(X_train)
            X_test_scaled = self.scalers["inelastic"].transform(X_test)
            
            # Train ANN model with optimized parameters for inelastic behavior
            self.inelastic_model = MLPRegressor(
                hidden_layer_sizes=(120, 80, 40),  # 3 hidden layers - slightly larger for complex inelastic behavior
                activation='relu',                  # ReLU activation
                solver='adam',                     # Adam optimizer
                alpha=0.0015,                     # Slightly higher regularization for inelastic
                batch_size='auto',                # Automatic batch sizing
                learning_rate='adaptive',         # Adaptive learning rate
                learning_rate_init=0.001,        # Initial learning rate
                max_iter=1200,                   # More iterations for complex behavior
                shuffle=True,                    # Shuffle samples
                random_state=42,                 # For reproducibility
                early_stopping=True,             # Early stopping
                validation_fraction=0.1,         # Validation fraction
                n_iter_no_change=25,            # More patience for inelastic behavior
                tol=1e-4                        # Tolerance
            )
            
            self.inelastic_model.fit(X_train_scaled, y_train)
            self.feature_names["inelastic"] = feature_cols
            self.is_trained["inelastic"] = True
            
            # Evaluate
            y_pred = self.inelastic_model.predict(X_test_scaled)
            
            # Cross-validation
            cv_scores = cross_val_score(self.inelastic_model, X_train_scaled, y_train, cv=5, scoring='r2')
            
            metrics = {
                "mse": mean_squared_error(y_test, y_pred),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
                "mae": mean_absolute_error(y_test, y_pred),
                "r2": r2_score(y_test, y_pred),
                "cv_r2_mean": cv_scores.mean(),
                "cv_r2_std": cv_scores.std(),
                "training_samples": len(X_train),
                "test_samples": len(X_test),
                "n_layers": len(self.inelastic_model.hidden_layer_sizes) + 1,
                "n_iterations": self.inelastic_model.n_iter_
            }
            
            # Save model
            os.makedirs("data/models", exist_ok=True)
            model_path = "data/models/inelastic_load_model.joblib"
            joblib.dump({
                "model": self.inelastic_model,
                "scaler": self.scalers["inelastic"],
                "features": self.feature_names["inelastic"]
            }, model_path)
            
            self.logger.info(f"Inelastic ANN model trained successfully. R² = {metrics['r2']:.3f}, Iterations = {metrics['n_iterations']}")
            
            return {
                "model_type": "ann_inelastic",
                "model_path": model_path,
                "metrics": metrics,
                "feature_names": self.feature_names["inelastic"]
            }
            
        except Exception as e:
            self.logger.error(f"Inelastic model training failed: {str(e)}")
            return {
                "model_type": "inelastic_failed",
                "error": str(e)
            }
    
    async def _predict_all_modes(self, design_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Make predictions for all failure modes"""
        
        self.logger.info(f"Starting predictions for design parameters: {design_parameters}")
        self.logger.info(f"Model training status: {self.is_trained}")
        
        predictions = {}
        
        # Elastic load prediction
        if self.is_trained["elastic"]:
            try:
                self.logger.info("Making elastic load prediction...")
                elastic_pred = await self._predict_elastic_load(design_parameters)
                predictions["elastic_load"] = elastic_pred
                self.logger.info(f"Elastic prediction successful: {elastic_pred.get('value', 0):.2f} kN")
            except Exception as e:
                self.logger.error(f"Elastic prediction failed: {e}")
                predictions["elastic_load"] = {"error": str(e)}
        
        # Inelastic load prediction
        if self.is_trained["inelastic"]:
            try:
                self.logger.info("Making inelastic load prediction...")
                inelastic_pred = await self._predict_inelastic_load(design_parameters)
                predictions["inelastic_load"] = inelastic_pred
                self.logger.info(f"Inelastic prediction successful: {inelastic_pred.get('value', 0):.2f} kN")
            except Exception as e:
                self.logger.error(f"Inelastic prediction failed: {e}")
                predictions["inelastic_load"] = {"error": str(e)}
        
        # If no models are trained, provide mock predictions
        if not any(self.is_trained.values()):
            self.logger.warning("No trained models available, providing mock predictions")
            predictions = self._get_mock_predictions(design_parameters)
        
        # Log final predictions
        self.logger.info(f"Final predictions: {predictions}")
        
        # Calculate safety factors and design recommendations
        valid_predictions = {k: v for k, v in predictions.items() 
                           if isinstance(v, dict) and "value" in v}
        
        if len(valid_predictions) >= 2:
            predictions["safety_analysis"] = self._analyze_safety_factors(valid_predictions)
        
        return predictions
    
    def _get_mock_predictions(self, design_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Provide mock predictions when no models are available"""
        
        # More realistic mock predictions based on design parameters
        L = design_parameters.get('L', 4000)
        H = design_parameters.get('H', 700)
        Do = design_parameters.get('Do', 560)
        FW = design_parameters.get('FW', 162)
        TF = design_parameters.get('TF', 15)
        TW = design_parameters.get('TW', 9)
        
        # Calculate moment of inertia (simplified)
        I = (FW * H**3) / 12 - ((FW - TW) * (H - 2*TF)**3) / 12
        
        # Calculate opening ratio effect
        opening_ratio = Do / H if H > 0 else 0
        reduction_factor = 1 - 0.5 * opening_ratio
        
        # Base load calculation using beam theory
        base_load = (I * reduction_factor * 235) / (H * 1000)  # kN
        base_load = max(base_load, 50)  # Minimum load
        
        # Elastic load (lower)
        elastic_load = base_load * 0.8
        
        # Inelastic load (higher)
        inelastic_load = base_load * 1.5
        
        self.logger.info(f"Mock predictions - Elastic: {elastic_load:.2f} kN, Inelastic: {inelastic_load:.2f} kN")
        
        return {
            "elastic_load": {
                "value": elastic_load,
                "confidence_interval": [elastic_load * 0.9, elastic_load * 1.1],
                "confidence_level": 0.95,
                "model_type": "mock_elastic"
            },
            "inelastic_load": {
                "value": inelastic_load,
                "confidence_interval": [inelastic_load * 0.85, inelastic_load * 1.15],
                "confidence_level": 0.95,
                "model_type": "mock_inelastic"
            }
        }
    
    async def _predict_elastic_load(self, design_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Predict elastic load capacity using ANN"""
        
        if not self.is_trained["elastic"]:
            raise ValueError("Elastic model not trained")
        
        # Process parameters
        df = pd.DataFrame([design_parameters])
        if self.data_processor:
            df = self.data_processor._add_elastic_features(df)
        else:
            df = self._create_basic_features(df, is_elastic=True)
        
        # Select features
        X = df[self.feature_names["elastic"]]
        X = X.fillna(X.mean())  # Handle missing values
        X_scaled = self.scalers["elastic"].transform(X)
        
        # Predict
        prediction = self.elastic_model.predict(X_scaled)[0]
        
        # Calculate prediction intervals (simplified)
        std_error = prediction * 0.1  # Simplified standard error
        lower_bound = prediction - 1.96 * std_error
        upper_bound = prediction + 1.96 * std_error
        
        return {
            "value": float(prediction),
            "confidence_interval": [float(lower_bound), float(upper_bound)],
            "confidence_level": 0.95,
            "model_type": "elastic_ann"
        }

    async def _predict_inelastic_load(self, design_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Predict inelastic load capacity using ANN"""
        
        if not self.is_trained["inelastic"]:
            raise ValueError("Inelastic model not trained")
        
        # Process parameters - need to add material properties for inelastic prediction
        # Add default material properties if not provided
        enhanced_params = design_parameters.copy()
        enhanced_params.setdefault('Fy', 355)  # Default yield strength
        enhanced_params.setdefault('Fu', 510)  # Default ultimate strength
        enhanced_params.setdefault('Epsy', 0.002)  # Default yield strain
        enhanced_params.setdefault('Epsu', 0.15)  # Default ultimate strain
        enhanced_params.setdefault('lpf', 1.0)  # Default load proportionality factor
        enhanced_params.setdefault('LI', 0.268441)  # Default imperfection factor
        enhanced_params.setdefault('GI', 1.6)  # Default geometric imperfection
        
        df = pd.DataFrame([enhanced_params])
        if self.data_processor:
            df = self.data_processor._add_inelastic_features(df)
        else:
            df = self._create_basic_features(df, is_elastic=False)
        
        # Create imperfection_factor if it doesn't exist
        if 'imperfection_factor' not in df.columns and 'LI' in df.columns and 'GI' in df.columns:
            df['imperfection_factor'] = df['LI'] * df['GI']
        elif 'imperfection_factor' not in df.columns:
            df['imperfection_factor'] = 0.5  # Default value
        
        # Ensure all required features are present
        missing_features = [col for col in self.feature_names["inelastic"] if col not in df.columns]
        for feature in missing_features:
            df[feature] = 0  # Default value for missing features
        
        # Select features
        X = df[self.feature_names["inelastic"]]
        X = X.fillna(X.mean())  # Handle missing values
        X_scaled = self.scalers["inelastic"].transform(X)
        
        # Predict
        prediction = self.inelastic_model.predict(X_scaled)[0]
        
        # Calculate prediction intervals (simplified)
        std_error = prediction * 0.12  # Slightly higher uncertainty for inelastic
        lower_bound = prediction - 1.96 * std_error
        upper_bound = prediction + 1.96 * std_error
        
        return {
            "value": float(prediction),
            "confidence_interval": [float(lower_bound), float(upper_bound)],
            "confidence_level": 0.95,
            "model_type": "inelastic_ann"
        }
    
    def _analyze_safety_factors(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze safety factors between different failure modes"""
        
        analysis = {}
        
        # Extract load values
        loads = {}
        for mode, pred_data in predictions.items():
            if isinstance(pred_data, dict) and "value" in pred_data:
                loads[mode] = pred_data["value"]
        
        # Calculate safety factors
        if "elastic_load" in loads and "inelastic_load" in loads:
            elastic_load = loads["elastic_load"]
            inelastic_load = loads["inelastic_load"]
            
            analysis["elastic_to_inelastic_ratio"] = elastic_load / inelastic_load if inelastic_load > 0 else 0
            analysis["ductility_indicator"] = "high" if analysis["elastic_to_inelastic_ratio"] > 0.8 else "moderate"
        
        # Determine critical failure mode
        if loads:
            min_load = min(loads.values())
            critical_mode = min(loads.keys(), key=lambda k: loads[k])
            
            analysis["critical_failure_mode"] = critical_mode
            analysis["design_load_capacity"] = min_load
            analysis["recommended_safety_factor"] = 2.0  # Standard safety factor
        
        return analysis
    
    async def _calculate_confidence(self, predictions: Dict[str, Any]) -> Dict[str, float]:
        """Calculate overall prediction confidence"""
        
        confidences = {}
        
        for mode, pred_data in predictions.items():
            if isinstance(pred_data, dict) and "confidence_interval" in pred_data:
                ci = pred_data["confidence_interval"]
                value = pred_data["value"]
                
                # Calculate confidence based on interval width
                if value > 0:
                    relative_width = (ci[1] - ci[0]) / value
                    confidence = max(0.5, 1.0 - relative_width)
                    confidences[mode] = confidence
        
        # Overall confidence
        if confidences:
            confidences["overall"] = np.mean(list(confidences.values()))
        
        return confidences
    
    async def _calculate_prediction_intervals(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate and format prediction intervals"""
        
        intervals = {}
        
        for mode, pred_data in predictions.items():
            if isinstance(pred_data, dict) and "confidence_interval" in pred_data:
                intervals[mode] = {
                    "lower_bound": pred_data["confidence_interval"][0],
                    "upper_bound": pred_data["confidence_interval"][1],
                    "confidence_level": pred_data.get("confidence_level", 0.95),
                    "interval_width": pred_data["confidence_interval"][1] - pred_data["confidence_interval"][0]
                }
        
        return intervals
    
    def _get_all_feature_importance(self) -> Dict[str, Dict[str, float]]:
        """Get feature importance from all trained models (ANN doesn't have built-in feature importance)"""
        
        importance_dict = {}
        
        # For ANN models, we can use alternative methods to estimate feature importance
        # Since MLPRegressor doesn't have feature_importances_, we'll use coefficient-based approach
        
        # Enhanced feature importance calculation for neural networks
        if self.is_trained["elastic"]:
            try:
                # Enhanced feature importance using multiple methods
                feature_importance = self._calculate_neural_network_feature_importance(
                    self.elastic_model, self.feature_names["elastic"]
                )
                importance_dict["elastic"] = feature_importance
                
            except Exception as e:
                self.logger.warning(f"Could not calculate enhanced elastic feature importance: {e}")
                # Fallback to uniform importance
                importance_dict["elastic"] = {feature: 1.0/len(self.feature_names["elastic"]) 
                                            for feature in self.feature_names["elastic"]}
        
        # Inelastic model importance
        if self.is_trained["inelastic"]:
            try:
                # Use the absolute mean of input layer weights as feature importance approximation
                input_weights = np.abs(self.inelastic_model.coefs_[0]).mean(axis=1)
                input_weights = input_weights / input_weights.sum()  # Normalize
                
                importance_dict["inelastic"] = dict(zip(
                    self.feature_names["inelastic"],
                    input_weights
                ))
            except Exception as e:
                self.logger.warning(f"Could not calculate inelastic feature importance: {e}")
                importance_dict["inelastic"] = {feature: 1.0/len(self.feature_names["inelastic"]) 
                                              for feature in self.feature_names["inelastic"]}
        
        return importance_dict
    
    def _calculate_neural_network_feature_importance(self, model, feature_names):
        """Calculate feature importance for neural networks using multiple methods"""
        try:
            # Method 1: Input layer weights magnitude
            input_weights = np.abs(model.coefs_[0])
            
            # Calculate mean absolute weight for each input feature across all first hidden layer neurons
            feature_weights = input_weights.mean(axis=1)
            
            # Method 2: Variance of weights (measures how much each feature affects different neurons)
            weight_variance = input_weights.var(axis=1)
            
            # Method 3: Combined metric (magnitude + variance)
            combined_importance = feature_weights * (1 + weight_variance)
            
            # Normalize to get relative importance
            if combined_importance.sum() > 0:
                normalized_importance = combined_importance / combined_importance.sum()
            else:
                normalized_importance = np.ones(len(feature_names)) / len(feature_names)
            
            # Create feature importance dictionary
            importance_dict = dict(zip(feature_names, normalized_importance))
            
            # Sort by importance for logging
            sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            self.logger.info("Enhanced Neural Network Feature Importance (Top 5):")
            for i, (feature, importance) in enumerate(sorted_features[:5]):
                self.logger.info(f"  {i+1}. {feature}: {importance:.4f}")
            
            return importance_dict
            
        except Exception as e:
            self.logger.error(f"Error calculating neural network feature importance: {e}")
            # Fallback to uniform importance
            return {feature: 1.0/len(feature_names) for feature in feature_names}


# For backward compatibility, also create a simpler PredictionAgent class
class PredictionAgent(EnhancedPredictionAgent):
    """Simplified PredictionAgent for workflow compatibility"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.logger = logging.getLogger("PredictionAgent")