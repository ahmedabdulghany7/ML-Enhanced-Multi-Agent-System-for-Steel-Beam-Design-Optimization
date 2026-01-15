import google.generativeai as genai
from typing import Dict, Any, List, Optional
import logging
import time
import json
from .base_agent import BaseAgent
from .memory_manager import MemoryManager
from config.api_keys import APIKeys

class GeminiAgent(BaseAgent):
    """Gemini Flash 1.5 LLM Agent for natural language interaction"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("GeminiAgent", config)
        
        # Configure Gemini
        genai.configure(api_key=APIKeys.GEMINI_API_KEY)
        
        # Initialize model
        self.model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            generation_config={
                "temperature": 0.1,
                "top_p": 0.8,
                "top_k": 40,
                "max_output_tokens": 2048,
            }
        )
        
        # Initialize memory
        self.memory_manager = MemoryManager()
        
        # System prompt for structural engineering
        self.system_prompt = """
        You are an expert structural engineer AI assistant specializing in cellular steel beam analysis.
        You have deep knowledge of:
        - Elastic and inelastic load predictions for perforated steel beams
        - Buckling analysis and ultimate load calculations
        - Structural optimization and design recommendations
        - Steel beam design codes and standards
        - Finite element analysis interpretation
        
        Always provide:
        - Technical accuracy in structural engineering concepts
        - Clear explanations of complex phenomena
        - Practical design recommendations
        - Safety considerations and code compliance
        - Quantitative analysis when possible
        
        Use professional engineering language while being accessible.
        """
    
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"GeminiAgent received state: {state}")
        start_time = time.time()
        
        try:
            # Store current analysis in memory
            self._store_analysis_memory(state)
            
            # Generate comprehensive report
            report = await self._generate_comprehensive_report(state)
            
            # Process user query if provided
            user_query = state.get("user_query", "")
            query_response = ""
            if user_query:
                query_response = await self._process_user_query(user_query, state)
            
            # Generate recommendations
            recommendations = await self._generate_recommendations(state)
            
            # Generate insights from memory
            memory_insights = self._generate_memory_insights()
            
            result = {
                "comprehensive_report": report,
                "query_response": query_response,
                "recommendations": recommendations,
                "memory_insights": memory_insights,
                "memory_summary": self.memory_manager.get_memory_summary()
            }
            
            execution_time = time.time() - start_time
            self.log_execution(state, result, execution_time)
            
            return {
                **state,
                "gemini_response": result,
                "agent_status": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"Gemini agent failed: {str(e)}")
            state.setdefault('errors', []).append(str(e))
            state['agent_status'] = 'failed'
            state['gemini_response'] = {'error': str(e)}
            return state
    
    async def analyze(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - analyze design and provide insights"""
        try:
            # Convert context to state format
            state = {
                "design_parameters": context.get("design_parameters", {}),
                "prediction_results": context.get("prediction_results", {}),
                "user_query": context.get("user_query", ""),
                "operation": "analysis"
            }
            
            # Use the execute method
            result = await self.execute(state)
            
            return result.get("gemini_response", {})
            
        except Exception as e:
            self.logger.error(f"Gemini analyze failed: {str(e)}")
            return {
                "comprehensive_report": "Analysis unavailable due to error",
                "query_response": "",
                "recommendations": [],
                "memory_insights": [],
                "error": str(e)
            }
    
    async def _generate_comprehensive_report(self, state: Dict[str, Any]) -> str:
        """Generate comprehensive structural analysis report"""
        
        # Prepare context from analysis results
        context = self._prepare_analysis_context(state)
        
        prompt = f"""
        {self.system_prompt}
        
        Generate a comprehensive structural engineering report for cellular steel beam analysis:
        
        Analysis Context:
        {context}
        
        Please provide a detailed report including:
        1. Executive Summary
        2. Beam Configuration Analysis
        3. Load Capacity Assessment (Elastic vs Inelastic)
        4. Buckling and Stability Analysis
        5. Critical Design Factors
        6. Performance Optimization Opportunities
        7. Safety and Code Compliance
        8. Risk Assessment
        9. Recommendations for Implementation
        
        Use technical terminology appropriate for structural engineers.
        Include quantitative analysis and specific design guidance.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            self.logger.error(f"Failed to generate report: {str(e)}")
            return f"Report generation failed: {str(e)}"
    
    async def _process_user_query(self, query: str, state: Dict[str, Any]) -> str:
        """Process specific user questions about the analysis"""
        
        # Search relevant memories
        relevant_memories = self.memory_manager.search_memories(query)
        memory_context = self._format_memory_context(relevant_memories[:3])
        
        # Prepare current analysis context
        analysis_context = self._prepare_analysis_context(state)
        
        prompt = f"""
        {self.system_prompt}
        
        Current Analysis Context:
        {analysis_context}
        
        Relevant Historical Context:
        {memory_context}
        
        User Question: {query}
        
        Please provide a detailed, technical answer based on the current analysis 
        and historical knowledge. Reference specific data points and calculations 
        where applicable.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            self.logger.error(f"Failed to process query: {str(e)}")
            return f"Query processing failed: {str(e)}"
    
    async def _generate_recommendations(self, state: Dict[str, Any]) -> List[str]:
        """Generate specific engineering recommendations"""
        
        context = self._prepare_analysis_context(state)
        
        prompt = f"""
        {self.system_prompt}
        
        Analysis Context:
        {context}
        
        Generate specific, actionable engineering recommendations for this cellular beam design.
        Focus on:
        - Design optimization opportunities
        - Safety improvements
        - Performance enhancements
        - Cost-effective solutions
        - Code compliance issues
        
        Provide 5-8 specific recommendations in a structured format.
        """
        
        try:
            response = self.model.generate_content(prompt)
            # Parse recommendations from response
            recommendations_text = response.text
            # Simple parsing - in practice, you might use more sophisticated NLP
            recommendations = [
                line.strip().lstrip('- ').lstrip('• ').lstrip('1234567890. ')
                for line in recommendations_text.split('\n')
                if line.strip() and (line.strip().startswith('-') or 
                                   line.strip().startswith('•') or 
                                   any(line.strip().startswith(f'{i}.') for i in range(1, 10)))
            ]
            
            return recommendations[:8]  # Limit to 8 recommendations
            
        except Exception as e:
            self.logger.error(f"Failed to generate recommendations: {str(e)}")
            return [f"Recommendation generation failed: {str(e)}"]
    
    def _store_analysis_memory(self, state: Dict[str, Any]) -> None:
        """Store current analysis in memory for future reference"""
        
        # Store episodic memory of this analysis
        self.memory_manager.store_episodic(
            agent="GeminiAgent",
            experience={
                "analysis_type": "cellular_beam_analysis",
                "design_parameters": state.get("design_parameters", {}),
                "predictions": state.get("prediction_results", {}),
                "optimization": state.get("optimization_results", {}),
                "timestamp": time.time()
            },
            importance=0.7
        )
        
        # Store semantic knowledge about design patterns
        if "optimization_results" in state:
            opt_results = state["optimization_results"]
            if "best_parameters" in opt_results:
                self.memory_manager.store_semantic(
                    key=f"optimal_design_{hash(str(opt_results['best_parameters']))%1000}",
                    agent="GeminiAgent",
                    knowledge={
                        "optimal_parameters": opt_results["best_parameters"],
                        "objective_value": opt_results.get("best_objective_value", 0),
                        "design_context": state.get("design_parameters", {}),
                        "performance_metrics": state.get("prediction_results", {})
                    },
                    importance=0.8
                )
    
    def _generate_memory_insights(self) -> List[str]:
        """Generate insights from historical memory"""
        
        insights = []
        
        # Analyze recent experiences
        recent_memories = self.memory_manager.recall_episodic(limit=5)
        if len(recent_memories) >= 3:
            insights.append(
                f"Based on {len(recent_memories)} recent analyses, "
                "common optimization patterns show emphasis on beam height and opening ratios."
            )
        
        # Analyze semantic knowledge
        memory_summary = self.memory_manager.get_memory_summary()
        if memory_summary["semantic_count"] > 0:
            insights.append(
                f"System has accumulated {memory_summary['semantic_count']} "
                "design patterns and optimization strategies."
            )
        
        # Add procedural insights
        if memory_summary["procedural_count"] > 0:
            insights.append(
                f"Learned {memory_summary['procedural_count']} "
                "analysis procedures for improved efficiency."
            )
        
        return insights
    
    def _to_serializable(self, obj):
        """Recursively convert numpy types to Python native types for JSON serialization."""
        import numpy as np
        if isinstance(obj, dict):
            return {k: self._to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._to_serializable(v) for v in obj]
        elif isinstance(obj, np.generic):
            return obj.item()
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        else:
            return obj

    def _prepare_analysis_context(self, state: Dict[str, Any]) -> str:
        """Prepare structured context from analysis results"""
        context_parts = []

        # Design parameters
        if "design_parameters" in state:
            params = self._to_serializable(state["design_parameters"])
            context_parts.append(f"Design Parameters: {json.dumps(params, indent=2)}")

        # Prediction results
        if "prediction_results" in state:
            pred_results = self._to_serializable(state["prediction_results"])
            if "error" not in pred_results:
                context_parts.append(f"Predictions: {json.dumps(pred_results, indent=2)}")

        # Evaluation results
        if "evaluation_results" in state:
            eval_results = self._to_serializable(state["evaluation_results"])
            if "error" not in eval_results:
                context_parts.append(f"Model Evaluation: {json.dumps(eval_results, indent=2)}")

        # Optimization results
        if "optimization_results" in state:
            opt_results = self._to_serializable(state["optimization_results"])
            if "error" not in opt_results:
                context_parts.append(f"Optimization Results: {json.dumps(opt_results, indent=2)}")

        # Design images (if generated)
        if "design_images" in state:
            images = state["design_images"]
            context_parts.append(f"Generated Design Images: {len(images)} visualizations created")

        return "\n\n".join(context_parts)
    
    def _format_memory_context(self, memories: List) -> str:
        """Format memory entries for context"""
        if not memories:
            return "No relevant historical context found."
        context_parts = []
        for memory in memories:
            # استخدم _to_serializable قبل json.dumps
            safe_content = self._to_serializable(memory.content)
            context_parts.append(
                f"Previous Analysis ({memory.timestamp.strftime('%Y-%m-%d')}): "
                f"{json.dumps(safe_content, indent=2)}"
            )
        return "\n\n".join(context_parts)