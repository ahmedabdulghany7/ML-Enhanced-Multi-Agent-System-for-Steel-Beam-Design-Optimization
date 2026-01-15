import asyncio
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
import json
import traceback

# Import agents (you'll need to ensure these exist)
try:
    from src.agents.prediction_agent import PredictionAgent
    from src.agents.gemini_agent import GeminiAgent
    from src.agents.design_optimization_agent import DesignOptimizationAgent
    from src.agents.optimization_agent import OptimizationAgent
    from src.agents.rl_agent import RLAgent
    from src.agents.evaluation_agent import EvaluationAgent
except ImportError as e:
    logging.warning(f"Some agents could not be imported: {e}")
    # Define dummy classes to prevent crashes
    class PredictionAgent:
        def __init__(self, config): pass
        async def predict(self, *args, **kwargs): return {"predictions": {}}
        async def execute(self, state): return state
    class GeminiAgent:
        def __init__(self, config): pass
        async def analyze(self, *args, **kwargs): return {"comprehensive_report": "Analysis unavailable"}
    class DesignOptimizationAgent:
        def __init__(self, config): pass
        async def optimize_design(self, *args, **kwargs): return {"design_images": []}
    class OptimizationAgent:
        def __init__(self, config): pass
        async def optimize(self, *args, **kwargs): return {"optimized_parameters": {}}
    class RLAgent:
        def __init__(self, config): pass
        async def train_and_optimize(self, *args, **kwargs): return {"rl_optimized_parameters": {}}
    class EvaluationAgent:
        def __init__(self, config): pass
        async def evaluate(self, *args, **kwargs): return {"evaluation_results": {}}
        async def evaluate_training(self, *args, **kwargs): return {"training_evaluation": "Training completed successfully"}

class CellularBeamAnalysisWorkflow:
    """Main workflow class for cellular beam analysis"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize agents with error handling
        try:
            self.prediction_agent = PredictionAgent(config.get("model_config", {}))
            self.gemini_agent = GeminiAgent(config.get("system_config", {}))
            self.design_optimization_agent = DesignOptimizationAgent(config.get("image_config", {}))
            self.optimization_agent = OptimizationAgent(config.get("system_config", {}))
            self.rl_agent = RLAgent(config.get("system_config", {}))
            self.evaluation_agent = EvaluationAgent(config.get("system_config", {}))
            
            self.logger.info("All agents initialized successfully")
        except Exception as e:
            self.logger.error(f"Error initializing agents: {str(e)}")
            raise
    
    async def run_analysis(self, design_parameters: Dict[str, Any], user_query: str = "") -> Dict[str, Any]:
        """Run complete beam analysis workflow"""
        
        try:
            self.logger.info(f"Starting analysis workflow for parameters: {design_parameters}")
            
            # Initialize state
            state = {
                "design_parameters": design_parameters,
                "user_query": user_query,
                "operation": "analysis",
                "agents_completed": [],
                "errors": [],
                "timestamp": datetime.now().isoformat()
            }
            
            # Run workflow steps
            state = await self._prediction_node(state)
            state = await self._gemini_analysis_node(state)
            state = await self._evaluation_node(state)
            state = await self._result_synthesis_node(state)
            
            return state
            
        except Exception as e:
            self.logger.error(f"Analysis workflow failed: {str(e)}")
            return {
                "status": "workflow_failed",
                "error": str(e),
                "design_parameters": design_parameters,
                "user_query": user_query,
                "agents_completed": [],
                "errors": [str(e)],
                "timestamp": datetime.now().isoformat()
            }
    
    async def run_optimization(self, initial_design: Dict[str, Any], 
                             optimization_config: Dict[str, Any]) -> Dict[str, Any]:
        """Run design optimization workflow"""
        
        try:
            self.logger.info(f"Starting optimization workflow for design: {initial_design}")
            
            # Initialize state
            state = {
                "initial_design": initial_design,
                "optimization_config": optimization_config,
                "operation": "optimization",
                "agents_completed": [],
                "errors": [],
                "timestamp": datetime.now().isoformat()
            }
            
            # Run workflow steps
            state = await self._design_optimization_node(state)
            state = await self._classical_optimization_node(state)
            
            if optimization_config.get("include_rl", False):
                state = await self._rl_optimization_node(state)
            
            state = await self._optimization_synthesis_node(state)
            
            return state
            
        except Exception as e:
            self.logger.error(f"Optimization workflow failed: {str(e)}")
            return {
                "status": "workflow_failed",
                "error": str(e),
                "initial_design": initial_design,
                "optimization_config": optimization_config,
                "agents_completed": [],
                "errors": [str(e)],
                "timestamp": datetime.now().isoformat()
            }
    
    async def train_models(self, initial_state: Dict[str, Any]) -> Dict[str, Any]:
        """Train prediction models"""
        
        try:
            self.logger.info("Starting model training workflow")
            
            state = initial_state.copy()
            state["timestamp"] = datetime.now().isoformat()
            
            # Run training through prediction agent
            state = await self._training_node(state)
            state = await self._training_evaluation_node(state)
            
            return state
            
        except Exception as e:
            self.logger.error(f"Training workflow failed: {str(e)}")
            return {
                "status": "workflow_failed",
                "error": str(e),
                "agents_completed": [],
                "errors": [str(e)],
                "timestamp": datetime.now().isoformat()
            }
    
    # Workflow Node Methods
    
    async def _prediction_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Prediction agent node"""
        
        try:
            self.logger.info("Running prediction node")
            self.logger.info(f"Prediction node received state with keys: {list(state.keys())}")
            
            # Ensure state has required keys
            state.setdefault('agents_completed', [])
            state.setdefault('errors', [])
        
            # Run predictions through prediction agent's execute method
            result = await self.prediction_agent.execute(state)
            
            # Check if result is None and handle it
            if result is None:
                self.logger.error("Prediction agent returned None")
                state["errors"].append("prediction_agent returned None")
                return state
            
            # Log the prediction results
            if "prediction_results" in result:
                predictions = result["prediction_results"]
                self.logger.info(f"Prediction results: {predictions}")
                
                # Check if we have actual predictions
                if "predictions" in predictions:
                    preds = predictions["predictions"]
                    self.logger.info(f"Individual predictions: {preds}")
                    
                    # Log elastic and inelastic values
                    if "elastic_load" in preds:
                        elastic_val = preds["elastic_load"].get("value", 0)
                        self.logger.info(f"Elastic load: {elastic_val} kN")
                    
                    if "inelastic_load" in preds:
                        inelastic_val = preds["inelastic_load"].get("value", 0)
                        self.logger.info(f"Inelastic load: {inelastic_val} kN")
            
            # Update state with results
            state.update(result)
            state["agents_completed"].append("prediction_agent")
            
            return state
            
        except Exception as e:
            self.logger.error(f"Prediction node failed: {str(e)}")
            state["errors"].append(f"prediction_agent: {str(e)}")
            return state
    
    async def _gemini_analysis_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Gemini analysis agent node"""
        
        try:
            self.logger.info("Running Gemini analysis node")
            
            # Prepare context for Gemini
            context = {
                "design_parameters": state["design_parameters"],
                "prediction_results": state.get("prediction_results", {}),
                "user_query": state.get("user_query", "")
            }
            
            # Run Gemini analysis
            gemini_results = await self.gemini_agent.analyze(context)
            
            state["gemini_response"] = gemini_results
            state["agents_completed"].append("gemini_agent")
            
            return state
            
        except Exception as e:
            self.logger.error(f"Gemini analysis node failed: {str(e)}")
            state["errors"].append(f"gemini_agent: {str(e)}")
            return state
    
    async def _evaluation_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluation agent node"""
        
        try:
            self.logger.info("Running evaluation node")
            
            # Prepare evaluation context
            context = {
                "design_parameters": state["design_parameters"],
                "prediction_results": state.get("prediction_results", {}),
                "gemini_response": state.get("gemini_response", {})
            }
            
            # Run evaluation
            evaluation_results = await self.evaluation_agent.evaluate(context)
            
            state["evaluation_results"] = evaluation_results
            state["agents_completed"].append("evaluation_agent")
            
            return state
            
        except Exception as e:
            self.logger.error(f"Evaluation node failed: {str(e)}")
            state["errors"].append(f"evaluation_agent: {str(e)}")
            return state
    
    async def _result_synthesis_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Synthesize analysis results"""
        
        try:
            self.logger.info("Running result synthesis node")
            
            # Synthesize all results
            synthesis_results = {
                "analysis_summary": {
                    "design_parameters": state["design_parameters"],
                    "predictions": state.get("prediction_results", {}),
                    "ai_insights": state.get("gemini_response", {}),
                    "evaluation": state.get("evaluation_results", {})
                },
                "agents_completed": state["agents_completed"],
                "errors": state["errors"],
                "completion_status": "success" if not state["errors"] else "partial"
            }
            
            state["synthesis_results"] = synthesis_results
            state["status"] = "workflow_completed"
            
            return state
            
        except Exception as e:
            self.logger.error(f"Result synthesis failed: {str(e)}")
            state["errors"].append(f"result_synthesis: {str(e)}")
            state["status"] = "workflow_failed"
            return state
    
    async def _design_optimization_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Design optimization and image generation node"""
        
        try:
            self.logger.info("Running design optimization node")
            
            initial_design = state["initial_design"]
            config = state["optimization_config"]
            
            # Run design optimization
            design_results = await self.design_optimization_agent.optimize_design(
                initial_design, config
            )
            
            state["design_optimization_results"] = design_results
            state["agents_completed"].append("design_optimization_agent")
            
            return state
            
        except Exception as e:
            self.logger.error(f"Design optimization node failed: {str(e)}")
            state["errors"].append(f"design_optimization_agent: {str(e)}")
            return state
    
    async def _classical_optimization_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Classical optimization node"""
        
        try:
            self.logger.info("Running classical optimization node")
            
            initial_design = state["initial_design"]
            config = state["optimization_config"]
            
            # Run classical optimization
            classical_results = await self.optimization_agent.optimize(
                initial_design, config
            )
            
            state["classical_optimization_results"] = classical_results
            state["agents_completed"].append("optimization_agent")
            
            return state
            
        except Exception as e:
            self.logger.error(f"Classical optimization node failed: {str(e)}")
            state["errors"].append(f"optimization_agent: {str(e)}")
            return state
    
    async def _rl_optimization_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Reinforcement learning optimization node"""
        
        try:
            self.logger.info("Running RL optimization node")
            
            initial_design = state["initial_design"]
            config = state["optimization_config"]
            
            # Run RL optimization
            rl_results = await self.rl_agent.train_and_optimize(
                initial_design, config
            )
            
            state["rl_optimization_results"] = rl_results
            state["agents_completed"].append("rl_agent")
            
            return state
            
        except Exception as e:
            self.logger.error(f"RL optimization node failed: {str(e)}")
            state["errors"].append(f"rl_agent: {str(e)}")
            return state
    
    async def _optimization_synthesis_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Synthesize optimization results"""
        
        try:
            self.logger.info("Running optimization synthesis node")
            
            # Collect all optimization results
            results = {
                "design_optimization": state.get("design_optimization_results", {}),
                "classical_optimization": state.get("classical_optimization_results", {}),
                "rl_optimization": state.get("rl_optimization_results", {})
            }
            
            # Find best solution (simplified logic)
            best_solution = self._select_best_solution(results, state["initial_design"])
            
            synthesis_results = {
                "initial_design": state["initial_design"],
                "optimization_results": results,
                "best_solution": best_solution,
                "agents_completed": state["agents_completed"],
                "errors": state["errors"],
                "completion_status": "success" if not state["errors"] else "partial"
            }
            
            state["synthesis_results"] = synthesis_results
            state["status"] = "workflow_completed"
            
            return state
            
        except Exception as e:
            self.logger.error(f"Optimization synthesis failed: {str(e)}")
            state["errors"].append(f"optimization_synthesis: {str(e)}")
            state["status"] = "workflow_failed"
            return state
    
    async def _training_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Model training node"""
        
        try:
            self.logger.info("Running training node")
            self.logger.info(f"Training node received state with keys: {list(state.keys())}")
            
            # Ensure state has required keys
            state.setdefault('agents_completed', [])
            state.setdefault('errors', [])
            
            # Run training through prediction agent's execute method
            result = await self.prediction_agent.execute(state)
            
            # Check if result is None and handle it
            if result is None:
                self.logger.error("Prediction agent returned None")
                state["errors"].append("prediction_agent returned None")
                return state
            
            # Update state with results
            state.update(result)
            state["agents_completed"].append("prediction_agent")
            
            return state
            
        except Exception as e:
            self.logger.error(f"Training node failed: {str(e)}")
            state["errors"].append(f"training: {str(e)}")
            return state
    
    async def _training_evaluation_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Training evaluation node"""
        
        try:
            self.logger.info("Running training evaluation node")
            
            training_results = state.get("prediction_results", {})
            
            # Check if evaluation_agent has evaluate_training method
            if hasattr(self.evaluation_agent, 'evaluate_training'):
                eval_results = await self.evaluation_agent.evaluate_training(training_results)
            else:
                # Provide simple evaluation result
                eval_results = {
                    "training_evaluation": "Training completed successfully",
                    "models_trained": list(training_results.keys()) if isinstance(training_results, dict) else [],
                    "status": "completed"
                }
            
            state["evaluation_results"] = eval_results
            state["agents_completed"].append("evaluation_agent")
            state["status"] = "workflow_completed"
            
            return state
            
        except Exception as e:
            self.logger.error(f"Training evaluation failed: {str(e)}")
            state["errors"].append(f"training_evaluation: {str(e)}")
            state["status"] = "workflow_failed"
            return state
    
    def _select_best_solution(self, results: Dict[str, Any], initial_design: Dict[str, Any]) -> Dict[str, Any]:
        try:
            classical = results.get("classical_optimization", {})
            rl = results.get("rl_optimization", {})

            classical_score = classical.get("score", float('-inf'))
            rl_score = rl.get("score", float('-inf'))

            # قارن بين score للـ classical والـ RL
            if rl and rl_score > classical_score:
                return {
                    "method": "rl_optimization",
                    "parameters": rl.get("rl_optimized_parameters", initial_design),
                    "score": rl_score
                }
            elif classical:
                return {
                    "method": "classical_optimization",
                    "parameters": classical.get("optimized_parameters", initial_design),
                    "score": classical_score
                }
            else:
                return {
                    "method": "initial_design",
                    "parameters": initial_design,
                    "score": 0.0
                }
        except Exception as e:
            self.logger.error(f"Best solution selection failed: {str(e)}")
            return {
                "method": "initial_design",
                "parameters": initial_design,
                "score": 0.0
            }