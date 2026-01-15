import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
import numpy as np
from typing import Dict, Any, List
import os
import time
import logging
from .base_agent import BaseAgent
from src.environments.cellular_beam_env import CellularBeamEnvironment

class RLAgent(BaseAgent):
    """Reinforcement Learning Agent using PPO for cellular beam optimization"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("RLAgent", config)
        
        self.model = None
        self.env = None
        self.training_history = []
        self.is_trained = False
        
        # RL specific configuration
        self.rl_config = {
            "algorithm": "PPO",
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "total_timesteps": 100000,
        }
        
        if config and "rl_config" in config:
            self.rl_config.update(config["rl_config"])
    
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"RLAgent received state: {state}")
        start_time = time.time()
        
        try:
            mode = state.get("workflow_mode", "optimization")
            
            if mode == "training" or not self.is_trained:
                # Train RL model
                training_results = await self._train_rl_model(state)
                
                result = {
                    "training_results": training_results,
                    "model_ready": self.is_trained
                }
            
            elif mode in ["optimization", "analysis"]:
                # Use trained model for optimization
                if not self.is_trained:
                    raise ValueError("RL model not trained. Please train first.")
                
                optimization_results = await self._optimize_design(state)
                result = {
                    "optimization_results": optimization_results,
                    "recommendations": self._generate_rl_recommendations(optimization_results)
                }
            
            else:
                raise ValueError(f"Unsupported workflow mode: {mode}")
            
            execution_time = time.time() - start_time
            self.log_execution(state, result, execution_time)
            
            return {
                **state,
                "rl_results": result,
                "agent_status": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"RL agent failed: {str(e)}")
            state.setdefault('errors', []).append(str(e))
            state['agent_status'] = 'failed'
            state['rl_results'] = {'error': str(e)}
            return state
    
    async def _train_rl_model(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Train PPO model for cellular beam optimization"""
        
        self.logger.info("Starting RL model training...")
        
        try:
            # Create environment
            self.env = CellularBeamEnvironment(self.config)
            
            # Wrap environment for monitoring
            os.makedirs("data/rl_logs", exist_ok=True)
            self.env = Monitor(self.env, "data/rl_logs/")
            
            # Initialize PPO model
            self.model = PPO(
                "MlpPolicy",
                self.env,
                learning_rate=self.rl_config["learning_rate"],
                n_steps=self.rl_config["n_steps"],
                batch_size=self.rl_config["batch_size"],
                verbose=1,
                tensorboard_log="data/rl_logs/"
            )
            
            # Train the model
            start_training_time = time.time()
            
            self.model.learn(total_timesteps=self.rl_config["total_timesteps"])
            
            training_time = time.time() - start_training_time
            
            # Save the model
            model_path = "data/models/cellular_beam_rl_model.zip"
            self.model.save(model_path)
            
            self.is_trained = True
            
            return {
                "model_path": model_path,
                "training_time": training_time,
                "total_timesteps": self.rl_config["total_timesteps"],
                "algorithm": self.rl_config["algorithm"]
            }
            
        except Exception as e:
            self.logger.error(f"RL training failed: {str(e)}")
            raise
    
    async def _optimize_design(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Use trained RL model to optimize a specific design"""
        
        if not self.is_trained:
            # Load pre-trained model if available
            model_path = "data/models/cellular_beam_rl_model.zip"
            if os.path.exists(model_path):
                self.model = PPO.load(model_path)
                self.is_trained = True
            else:
                raise ValueError("No trained RL model available")
        
        try:
            # Get initial design
            initial_design = state.get("design_parameters", {})
            if not initial_design:
                raise ValueError("No initial design parameters provided")
            
            # Create environment with initial design
            env = CellularBeamEnvironment(self.config)
            obs, _ = env.reset(options={"initial_design": initial_design})
            
            # Run optimization episode
            optimization_trajectory = []
            total_reward = 0
            step_count = 0
            
            while step_count < 50:  # Maximum optimization steps
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                
                total_reward += reward
                step_count += 1
                
                # Record trajectory
                if info and "design_parameters" in info:
                    optimization_trajectory.append({
                        "step": step_count,
                        "reward": reward,
                        "cumulative_reward": total_reward,
                        "design": info["design_parameters"].copy(),
                        "design_valid": info.get("design_valid", True)
                    })
                
                if terminated or truncated:
                    break
            
            # Find best design from trajectory
            valid_designs = [t for t in optimization_trajectory if t["design_valid"]]
            
            if valid_designs:
                best_step = max(valid_designs, key=lambda x: x["cumulative_reward"])
                optimized_design = best_step["design"]
                optimization_success = True
            else:
                optimized_design = initial_design
                optimization_success = False
            
            # Calculate improvement metrics
            improvement_metrics = self._calculate_improvement_metrics(
                initial_design, optimized_design, optimization_trajectory
            )
            
            return {
                "initial_design": initial_design,
                "optimized_design": optimized_design,
                "optimization_success": optimization_success,
                "total_reward": total_reward,
                "optimization_steps": step_count,
                "trajectory": optimization_trajectory,
                "improvement_metrics": improvement_metrics,
                "best_step_info": best_step if valid_designs else None
            }
            
        except Exception as e:
            self.logger.error(f"RL optimization failed: {str(e)}")
            raise
    
    def _calculate_improvement_metrics(self, initial_design: Dict[str, Any], 
                                     optimized_design: Dict[str, Any],
                                     trajectory: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate improvement metrics between initial and optimized design"""
        
        try:
            # Calculate performance for both designs
            initial_performance = self._evaluate_design_performance(initial_design)
            optimized_performance = self._evaluate_design_performance(optimized_design)
            
            # Calculate improvements
            improvements = {}
            
            for metric in ["load_capacity", "weight", "cost"]:
                initial_val = initial_performance.get(metric, 0)
                optimized_val = optimized_performance.get(metric, 0)
                
                if initial_val > 0:
                    if metric == "load_capacity":
                        # Higher is better for load capacity
                        improvement = (optimized_val - initial_val) / initial_val * 100
                    else:
                        # Lower is better for weight and cost
                        improvement = (initial_val - optimized_val) / initial_val * 100
                    
                    improvements[f"{metric}_improvement_percent"] = improvement
                    improvements[f"initial_{metric}"] = initial_val
                    improvements[f"optimized_{metric}"] = optimized_val
            
            # Overall improvement score
            load_improvement = improvements.get("load_capacity_improvement_percent", 0)
            weight_improvement = improvements.get("weight_improvement_percent", 0)
            cost_improvement = improvements.get("cost_improvement_percent", 0)
            
            # Weighted overall score (load capacity is most important)
            overall_improvement = (0.6 * load_improvement + 0.2 * weight_improvement + 0.2 * cost_improvement)
            improvements["overall_improvement_score"] = overall_improvement
            
            return improvements
            
        except Exception as e:
            self.logger.error(f"Failed to calculate improvement metrics: {str(e)}")
            return {"error": str(e)}
    
    def _evaluate_design_performance(self, design: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate performance metrics for a design"""
        
        try:
            # Use the same performance calculation as the environment
            temp_env = CellularBeamEnvironment(self.config)
            
            # Calculate load capacity
            load_capacity = temp_env._calculate_elastic_load(design)
            
            # Calculate weight
            weight = temp_env._calculate_weight(design)
            
            # Calculate cost
            cost = temp_env._calculate_cost(design)
            
            return {
                "load_capacity": load_capacity,
                "weight": weight,
                "cost": cost,
                "strength_to_weight_ratio": load_capacity / weight if weight > 0 else 0
            }
            
        except Exception as e:
            self.logger.error(f"Failed to evaluate design performance: {str(e)}")
            return {"error": str(e)}
    
    def _generate_rl_recommendations(self, optimization_results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on RL optimization results"""
        
        recommendations = []
        
        try:
            if "optimization_success" in optimization_results and optimization_results["optimization_success"]:
                improvement_metrics = optimization_results.get("improvement_metrics", {})
                overall_improvement = improvement_metrics.get("overall_improvement_score", 0)
                
                if overall_improvement > 10:
                    recommendations.append(
                        f"RL optimization achieved {overall_improvement:.1f}% overall improvement. "
                        "The optimized design shows significant performance gains."
                    )
                else:
                    recommendations.append(
                        "RL optimization completed but showed minimal improvement. "
                        "The initial design may already be near-optimal."
                    )
            
            else:
                recommendations.append(
                    "RL optimization did not find significant improvements. "
                    "Consider adjusting optimization parameters or exploring different approaches."
                )
            
            # General RL recommendations
            recommendations.append(
                "RL-based optimization excels at exploring complex design spaces. "
                "Consider combining these results with classical optimization methods."
            )
            
        except Exception as e:
            self.logger.error(f"Failed to generate RL recommendations: {str(e)}")
            recommendations.append("Error generating RL-specific recommendations.")
        
        return recommendations

    async def train_and_optimize(self, initial_design: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - train and optimize using RL"""
        try:
            # Convert to state format
            state = {
                "initial_design": initial_design,
                "optimization_config": config,
                "workflow_mode": "optimization",
                "operation": "rl_optimization"
            }
            
            # Use the execute method
            result = await self.execute(state)
            
            return result.get("rl_results", {})
            
        except Exception as e:
            self.logger.error(f"RL train_and_optimize failed: {str(e)}")
            return {
                "method": "failed",
                "error": str(e),
                "rl_optimized_parameters": initial_design
            }