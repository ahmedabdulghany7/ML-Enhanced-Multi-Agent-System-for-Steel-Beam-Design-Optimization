import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, Any, List
import logging

class VisualizationUtils:
    """Utilities for creating visualizations"""
    
    def __init__(self):
        self.logger = logging.getLogger("VisualizationUtils")
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_correlation_matrix(self, df: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
        """Create correlation matrix heatmap"""
        
        # Calculate correlation matrix
        corr = df.corr()
        
        # Create plotly heatmap
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale='RdBu',
            zmid=0
        ))
        
        fig.update_layout(
            title=title,
            width=800,
            height=600
        )
        
        return fig
    
    def plot_feature_importance(self, importance_dict: Dict[str, float], 
                               title: str = "Feature Importance") -> go.Figure:
        """Plot feature importance"""
        
        features = list(importance_dict.keys())
        importance = list(importance_dict.values())
        
        # Sort by importance
        sorted_pairs = sorted(zip(features, importance), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_pairs)
        
        fig = go.Figure(data=go.Bar(
            x=list(importance),
            y=list(features),
            orientation='h',
            marker_color='lightblue'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Importance",
            yaxis_title="Features",
            height=max(400, len(features) * 30)
        )
        
        return fig
    
    def plot_prediction_comparison(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                  title: str = "Prediction vs Actual") -> go.Figure:
        """Plot prediction vs actual values"""
        
        # Create scatter plot
        fig = go.Figure(data=go.Scatter(
            x=y_true,
            y=y_pred,
            mode='markers',
            marker=dict(color='blue', alpha=0.6),
            name='Predictions'
        ))
        
        # Add perfect prediction line
        min_val = min(min(y_true), min(y_pred))
        max_val = max(max(y_true), max(y_pred))
        
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            line=dict(color='red', dash='dash'),
            name='Perfect Prediction'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Actual Values",
            yaxis_title="Predicted Values",
            width=600,
            height=600
        )
        
        return fig
    
    def plot_optimization_trajectory(self, trajectory_data: List[Dict[str, Any]], 
                                   title: str = "Optimization Trajectory") -> go.Figure:
        """Plot optimization trajectory"""
        
        if not trajectory_data:
            return go.Figure()
        
        steps = [t["step"] for t in trajectory_data]
        rewards = [t["cumulative_reward"] for t in trajectory_data]
        
        fig = go.Figure(data=go.Scatter(
            x=steps,
            y=rewards,
            mode='lines+markers',
            line=dict(color='blue', width=2),
            marker=dict(size=6)
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Optimization Step",
            yaxis_title="Cumulative Reward",
            width=800,
            height=400
        )
        
        return fig
    
    def plot_beam_cross_section(self, beam_params: Dict[str, Any]) -> go.Figure:
        """Plot beam cross-section"""
        
        # Extract parameters
        H = beam_params.get('H', 700) / 1000  # Convert to meters
        FW = beam_params.get('FW', 162) / 1000
        TF = beam_params.get('TF', 15) / 1000
        TW = beam_params.get('TW', 9) / 1000
        Do = beam_params.get('Do', 560) / 1000
        
        fig = go.Figure()
        
        # Draw beam outline
        # Top flange
        fig.add_shape(
            type="rect",
            x0=-FW/2, y0=H/2-TF,
            x1=FW/2, y1=H/2,
            fillcolor="lightblue",
            line=dict(color="blue")
        )
        
        # Bottom flange
        fig.add_shape(
            type="rect",
            x0=-FW/2, y0=-H/2,
            x1=FW/2, y1=-H/2+TF,
            fillcolor="lightblue",
            line=dict(color="blue")
        )
        
        # Web
        fig.add_shape(
            type="rect",
            x0=-TW/2, y0=-H/2+TF,
            x1=TW/2, y1=H/2-TF,
            fillcolor="lightblue",
            line=dict(color="blue")
        )
        
        # Opening
        fig.add_shape(
            type="circle",
            x0=-Do/2, y0=-Do/2,
            x1=Do/2, y1=Do/2,
            fillcolor="white",
            line=dict(color="red")
        )
        
        fig.update_layout(
            title="Beam Cross-Section",
            xaxis_title="Width (m)",
            yaxis_title="Height (m)",
            showlegend=False,
            width=400,
            height=400,
            xaxis=dict(scaleanchor="y", scaleratio=1)
        )
        
        return fig
    
    def create_dashboard(self, analysis_results: Dict[str, Any]) -> List[go.Figure]:
        """Create comprehensive analysis dashboard"""
        
        figures = []
        
        # Prediction comparison if available
        if "predictions" in analysis_results:
            predictions = analysis_results["predictions"]
            pred_fig = self._create_predictions_chart(predictions)
            figures.append(pred_fig)
        
        # Feature importance if available
        if "feature_importance" in analysis_results:
            importance = analysis_results["feature_importance"]
            if importance:
                for model_name, importance_dict in importance.items():
                    if isinstance(importance_dict, dict):
                        fig = self.plot_feature_importance(
                            importance_dict, 
                            f"Feature Importance - {model_name}"
                        )
                        figures.append(fig)
        
        # Optimization trajectory if available
        if "optimization_trajectory" in analysis_results:
            trajectory = analysis_results["optimization_trajectory"]
            traj_fig = self.plot_optimization_trajectory(trajectory)
            figures.append(traj_fig)
        
        return figures
    
    def _create_predictions_chart(self, predictions: Dict[str, Any]) -> go.Figure:
        """Create predictions visualization chart"""
        
        modes = []
        values = []
        lower_bounds = []
        upper_bounds = []
        
        for mode, pred_data in predictions.items():
            if isinstance(pred_data, dict) and "value" in pred_data:
                modes.append(mode.replace('_', ' ').title())
                values.append(pred_data['value'])
                
                if "confidence_interval" in pred_data:
                    ci = pred_data["confidence_interval"]
                    lower_bounds.append(ci[0])
                    upper_bounds.append(ci[1])
                else:
                    lower_bounds.append(pred_data['value'] * 0.9)
                    upper_bounds.append(pred_data['value'] * 1.1)
        
        fig = go.Figure()
        
        # Add bars with error bars
        fig.add_trace(go.Bar(
            x=modes,
            y=values,
            name="Predicted Load",
            marker_color="lightblue",
            error_y=dict(
                type='data',
                symmetric=False,
                array=[ub - val for ub, val in zip(upper_bounds, values)],
                arrayminus=[val - lb for lb, val in zip(lower_bounds, values)],
                visible=True
            )
        ))
        
        fig.update_layout(
            title="Load Predictions with Confidence Intervals",
            xaxis_title="Load Type",
            yaxis_title="Load (kN)",
            height=400,
            showlegend=False
        )
        
        return fig