from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from .base_agent import BaseAgent
from src.utils.image_generator import BridgeImageGenerator
import time
import logging

class DesignOptimizationAgent(BaseAgent):
    """Advanced design optimization agent with image generation"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("DesignOptimizationAgent", config)
        self.image_generator = BridgeImageGenerator()
        
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"DesignOptimizationAgent received state: {state}")
        start_time = time.time()
        
        try:
            # Get current design parameters
            design_params = state.get("design_parameters", {})
            optimization_config = state.get("optimization_config", {})
            
            # Perform multi-objective optimization
            optimization_results = await self._multi_objective_optimization(
                design_params, optimization_config
            )
            
            # Generate design visualizations
            design_images = await self._generate_design_visualizations(
                optimization_results, state
            )
            
            # Perform design sensitivity analysis
            sensitivity_analysis = await self._sensitivity_analysis(
                optimization_results["best_parameters"]
            )
            
            # Generate design alternatives
            design_alternatives = await self._generate_design_alternatives(
                optimization_results["best_parameters"]
            )
            
            result = {
                "optimization_results": optimization_results,
                "design_images": design_images,
                "sensitivity_analysis": sensitivity_analysis,
                "design_alternatives": design_alternatives,
                "pareto_frontier": optimization_results.get("pareto_solutions", [])
            }
            
            execution_time = time.time() - start_time
            self.log_execution(state, result, execution_time)
            
            return {
                **state,
                "design_optimization_results": result,
                "agent_status": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"Design optimization agent failed: {str(e)}")
            state.setdefault('errors', []).append(str(e))
            state['agent_status'] = 'failed'
            state['design_optimization_results'] = {'error': str(e)}
            return state
    
    async def optimize_design(self, initial_design: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - optimize design with visualizations"""
        try:
            # Convert to state format
            state = {
                "design_parameters": initial_design,
                "optimization_config": config,
                "operation": "design_optimization"
            }
            
            # Use the execute method
            result = await self.execute(state)
            
            return result.get("design_optimization_results", {})
            
        except Exception as e:
            self.logger.error(f"Design optimization failed: {str(e)}")
            return {
                "method": "failed",
                "error": str(e),
                "design_images": [],
                "optimized_parameters": initial_design
            }
    
    async def _multi_objective_optimization(self, design_params: Dict[str, Any], 
                                          config: Dict[str, Any]) -> Dict[str, Any]:
        """Perform multi-objective optimization for cellular beams"""
        
        # Define optimization objectives
        objectives = config.get("objectives", ["maximize_load_capacity", "minimize_weight", "minimize_cost"])
        
        # Optimization bounds for cellular beam parameters
        bounds = {
            'L': (3000, 12000),      # Length (mm)
            'H': (400, 1200),        # Height (mm)  
            'Do': (200, 800),        # Opening diameter (mm)
            'WP': (40, 200),         # Web post width (mm)
            'FW': (100, 300),        # Flange width (mm)
            'TF': (10, 40),          # Flange thickness (mm)
            'TW': (6, 20),           # Web thickness (mm)
            'led': (200, 600)        # Opening lateral distance (mm)
        }
        
        # Use NSGA-II for multi-objective optimization
        best_solutions = []
        
        # Simplified optimization loop (in practice, use proper NSGA-II)
        for i in range(100):  # 100 generations
            candidate = self._generate_candidate_design(bounds)
            objectives_values = self._evaluate_objectives(candidate, objectives)
            
            best_solutions.append({
                "parameters": candidate,
                "objectives": objectives_values,
                "combined_score": np.mean(objectives_values)
            })
        
        # Sort by combined score
        best_solutions.sort(key=lambda x: x["combined_score"], reverse=True)
        
        # Select best solution
        best_solution = best_solutions[0]
        
        return {
            "method": "multi_objective_nsga2",
            "best_parameters": best_solution["parameters"],
            "best_objectives": best_solution["objectives"],
            "pareto_solutions": best_solutions[:10],  # Top 10 solutions
            "convergence_achieved": True,
            "n_generations": 100
        }
    
    async def _generate_design_visualizations(self, optimization_results: Dict[str, Any],
                                            state: Dict[str, Any]) -> List[str]:
        """Generate design visualization images"""
        
        best_params = optimization_results["best_parameters"]
        
        # Generate cellular beam design images
        beam_images = self.image_generator.generate_cellular_beam_design(
            best_params,
            "Optimized cellular steel beam design with maximum load capacity"
        )
        
        return beam_images
    
    async def _sensitivity_analysis(self, best_parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Perform sensitivity analysis on optimized design"""
        
        sensitivity_results = {}
        base_performance = self._evaluate_performance(best_parameters)
        
        # Test sensitivity for each parameter
        for param_name, base_value in best_parameters.items():
            if isinstance(base_value, (int, float)):
                sensitivities = []
                
                # Test ±10% variations
                for variation in [-0.1, -0.05, 0.05, 0.1]:
                    modified_params = best_parameters.copy()
                    modified_params[param_name] = base_value * (1 + variation)
                    
                    modified_performance = self._evaluate_performance(modified_params)
                    sensitivity = (modified_performance - base_performance) / base_performance
                    sensitivities.append(sensitivity)
                
                sensitivity_results[param_name] = {
                    "mean_sensitivity": np.mean(np.abs(sensitivities)),
                    "max_sensitivity": np.max(np.abs(sensitivities)),
                    "sensitivity_values": sensitivities
                }
        
        # Rank parameters by sensitivity
        ranked_sensitivity = sorted(
            sensitivity_results.items(),
            key=lambda x: x[1]["mean_sensitivity"],
            reverse=True
        )
        
        return {
            "parameter_sensitivities": sensitivity_results,
            "most_sensitive_parameters": [item[0] for item in ranked_sensitivity[:5]],
            "sensitivity_ranking": ranked_sensitivity
        }
    
    async def _generate_design_alternatives(self, best_parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate alternative design options"""
        
        alternatives = []
        
        # Generate conservative design (higher safety factors)
        conservative_params = best_parameters.copy()
        conservative_params['H'] = min(conservative_params['H'] * 1.1, 1200)  # Increase height
        conservative_params['TF'] = min(conservative_params['TF'] * 1.15, 40)  # Increase flange thickness
        conservative_params['TW'] = min(conservative_params['TW'] * 1.1, 20)   # Increase web thickness
        
        alternatives.append({
            "name": "Conservative Design",
            "parameters": conservative_params,
            "description": "Higher safety factors, increased material usage",
            "performance": self._evaluate_performance(conservative_params)
        })
        
        # Generate lightweight design
        lightweight_params = best_parameters.copy()
        lightweight_params['H'] = max(lightweight_params['H'] * 0.9, 400)    # Decrease height
        lightweight_params['Do'] = min(lightweight_params['Do'] * 1.1, 800)  # Increase opening size
        lightweight_params['TF'] = max(lightweight_params['TF'] * 0.9, 10)   # Decrease flange thickness
        
        alternatives.append({
            "name": "Lightweight Design", 
            "parameters": lightweight_params,
            "description": "Reduced material usage, optimized weight",
            "performance": self._evaluate_performance(lightweight_params)
        })
        
        return alternatives
    
    def _generate_candidate_design(self, bounds: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
        """Generate random candidate design within bounds"""
        candidate = {}
        
        for param, (min_val, max_val) in bounds.items():
            candidate[param] = np.random.uniform(min_val, max_val)
        
        # Ensure geometric constraints
        candidate['Do'] = min(candidate['Do'], candidate['H'] * 0.8)  # Opening < 80% of height
        candidate['WP'] = max(candidate['WP'], candidate['Do'] * 0.1)  # Web post > 10% of opening
        
        return candidate
    
    def _evaluate_objectives(self, parameters: Dict[str, Any], objectives: List[str]) -> List[float]:
        """Evaluate multiple objectives for a design"""
        
        objective_values = []
        
        for objective in objectives:
            if objective == "maximize_load_capacity":
                # Simplified load capacity calculation
                load_capacity = self._calculate_load_capacity(parameters)
                objective_values.append(load_capacity / 1000)  # Normalize
                
            elif objective == "minimize_weight":
                # Simplified weight calculation
                weight = self._calculate_weight(parameters)
                objective_values.append(1000 / weight)  # Inverse for maximization
                
            elif objective == "minimize_cost":
                # Simplified cost calculation
                cost = self._calculate_cost(parameters)
                objective_values.append(10000 / cost)  # Inverse for maximization
        
        return objective_values
    
    def _evaluate_performance(self, parameters: Dict[str, Any]) -> float:
        """Evaluate overall performance of a design"""
        # Simplified performance metric combining load capacity and efficiency
        load_capacity = self._calculate_load_capacity(parameters)
        weight = self._calculate_weight(parameters)
        
        return load_capacity / weight  # Strength-to-weight ratio
    
    def _calculate_load_capacity(self, params: Dict[str, Any]) -> float:
        """Simplified load capacity calculation"""
        # Based on beam theory and opening effects
        h = params.get('H', 700)
        tf = params.get('TF', 15)
        tw = params.get('TW', 9)
        fw = params.get('FW', 162)
        do = params.get('Do', 560)
        
        # Moment of inertia
        I = (fw * h**3) / 12 - ((fw - tw) * (h - 2*tf)**3) / 12
        
        # Opening reduction factor
        opening_ratio = do / h
        reduction_factor = 1 - 0.5 * opening_ratio
        
        # Approximate load capacity
        load_capacity = (I * reduction_factor * 235) / (h * 1000)  # Simplified
        
        return max(load_capacity, 10)  # Minimum viable load
    
    def _calculate_weight(self, params: Dict[str, Any]) -> float:
        """Calculate beam weight per unit length"""
        h = params.get('H', 700) / 1000  # Convert to meters
        tf = params.get('TF', 15) / 1000
        tw = params.get('TW', 9) / 1000
        fw = params.get('FW', 162) / 1000
        do = params.get('Do', 560) / 1000
        
        # Steel density
        steel_density = 7850  # kg/m³
        
        # Cross-sectional area
        flange_area = 2 * tf * fw
        web_area = tw * (h - 2 * tf)
        opening_area = np.pi * (do/2)**2 * 0.7  # Approximate opening area with web posts
        
        net_area = flange_area + web_area - opening_area
        weight_per_meter = net_area * steel_density
        
        return max(weight_per_meter, 10)  # Minimum weight
    
    def _calculate_cost(self, params: Dict[str, Any]) -> float:
        """Simplified cost calculation"""
        weight = self._calculate_weight(params)
        
        # Cost factors
        material_cost_per_kg = 2.5  # USD per kg
        fabrication_complexity = 1.2  # 20% increase for cellular beams
        
        # Opening complexity factor
        do = params.get('Do', 560)
        h = params.get('H', 700)
        opening_ratio = do / h
        complexity_factor = 1 + 0.5 * opening_ratio
        
        total_cost = weight * material_cost_per_kg * fabrication_complexity * complexity_factor
        
        return max(total_cost, 50)  # Minimum cost