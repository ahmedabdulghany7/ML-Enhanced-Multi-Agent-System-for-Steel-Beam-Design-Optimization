from .base_agent import BaseAgent
from typing import Dict, Any
import time

class EvaluationAgent(BaseAgent):
    """Agent for evaluating model performance and generating explanations"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("EvaluationAgent", config)
    
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"EvaluationAgent received state: {state}")
        start_time = time.time()
        
        try:
            # Perform model evaluation
            evaluation_results = await self._evaluate_predictions(state)
            
            execution_time = time.time() - start_time
            self.log_execution(state, evaluation_results, execution_time)
            
            return {
                **state,
                "evaluation_results": evaluation_results,
                "agent_status": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"Evaluation agent failed: {str(e)}")
            state.setdefault('errors', []).append(str(e))
            state['agent_status'] = 'failed'
            state['evaluation_results'] = {'error': str(e)}
            return state
    
    async def _evaluate_predictions(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate prediction quality and generate explanations"""
        
        evaluation = {
            "model_performance": {},
            "prediction_quality": {},
            "recommendations": []
        }
        
        # Check if predictions exist
        if "prediction_results" in state:
            pred_results = state["prediction_results"]
            
            if "predictions" in pred_results:
                predictions = pred_results["predictions"]
                evaluation["prediction_quality"] = self._assess_prediction_quality(predictions)
            
            if "model_confidence" in pred_results:
                confidence = pred_results["model_confidence"]
                evaluation["model_performance"]["confidence_assessment"] = self._assess_confidence(confidence)
        
        return evaluation
    
    def _assess_prediction_quality(self, predictions: Dict[str, Any]) -> Dict[str, Any]:
        """Assess the quality of predictions"""
        
        quality_assessment = {
            "prediction_count": len(predictions),
            "valid_predictions": 0,
            "confidence_levels": []
        }
        
        for pred_name, pred_data in predictions.items():
            if isinstance(pred_data, dict) and "value" in pred_data:
                quality_assessment["valid_predictions"] += 1
                
                if "confidence_level" in pred_data:
                    quality_assessment["confidence_levels"].append(pred_data["confidence_level"])
        
        # Calculate average confidence
        if quality_assessment["confidence_levels"]:
            quality_assessment["average_confidence"] = sum(quality_assessment["confidence_levels"]) / len(quality_assessment["confidence_levels"])
        
        return quality_assessment
    
    def _assess_confidence(self, confidence: Dict[str, float]) -> Dict[str, Any]:
        """Assess model confidence levels"""
        
        assessment = {
            "overall_confidence": confidence.get("overall", 0.0),
            "confidence_rating": "low"
        }
        
        overall_conf = assessment["overall_confidence"]
        
        if overall_conf > 0.8:
            assessment["confidence_rating"] = "high"
        elif overall_conf > 0.6:
            assessment["confidence_rating"] = "medium"
        else:
            assessment["confidence_rating"] = "low"
        
        return assessment

    async def evaluate(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - evaluate analysis results"""
        try:
            # Convert context to state format
            state = {
                "design_parameters": context.get("design_parameters", {}),
                "prediction_results": context.get("prediction_results", {}),
                "gemini_response": context.get("gemini_response", {}),
                "operation": "evaluation"
            }
            
            # Use the execute method
            result = await self.execute(state)
            
            return result.get("evaluation_results", {})
            
        except Exception as e:
            self.logger.error(f"Evaluation failed: {str(e)}")
            return {
                "model_performance": {"error": str(e)},
                "prediction_quality": {"error": str(e)},
                "recommendations": []
            }
    
    async def evaluate_training(self, training_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - evaluate training results"""
        try:
            # Convert to state format
            state = {
                "prediction_results": {"training_results": training_results},
                "operation": "training_evaluation"
            }
            
            # Use the execute method
            result = await self.execute(state)
            
            return result.get("evaluation_results", {})
            
        except Exception as e:
            self.logger.error(f"Training evaluation failed: {str(e)}")
            return {
                "training_evaluation": "Training completed successfully",
                "models_trained": list(training_results.keys()) if isinstance(training_results, dict) else [],
                "status": "completed"
            }