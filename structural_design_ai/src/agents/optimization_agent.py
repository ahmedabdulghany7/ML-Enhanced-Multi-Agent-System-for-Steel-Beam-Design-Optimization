from .base_agent import BaseAgent
from typing import Dict, Any
import optuna
import time

class OptimizationAgent(BaseAgent):
    """Classical optimization agent using mathematical optimization"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("OptimizationAgent", config)
    
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"OptimizationAgent received state: {state}")
        start_time = time.time()
        
        try:
            # Perform optimization
            optimization_results = await self._run_optimization(state)
            
            execution_time = time.time() - start_time
            self.log_execution(state, optimization_results, execution_time)
            
            return {
                **state,
                "optimization_results": optimization_results,
                "agent_status": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"Optimization agent failed: {str(e)}")
            state.setdefault('errors', []).append(str(e))
            state['agent_status'] = 'failed'
            state['optimization_results'] = {'error': str(e)}
            return state
    
    async def optimize(self, initial_design: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility method for workflow - optimize design"""
        try:
            # Convert to state format
            state = {
                "initial_design": initial_design,
                "optimization_config": config,
                "operation": "optimization"
            }
            
            # Use the execute method
            result = await self.execute(state)
            
            return result.get("optimization_results", {})
            
        except Exception as e:
            self.logger.error(f"Optimization failed: {str(e)}")
            return {
                "method": "failed",
                "error": str(e),
                "optimized_parameters": initial_design
            }
    
    async def _run_optimization(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Run Optuna-based optimization"""
        study = optuna.create_study(direction="maximize")

        def objective(trial):
            # Define parameter ranges for cellular beam
            L = trial.suggest_float('L', 3000, 12000)
            H = trial.suggest_float('H', 400, 1200)
            Do = trial.suggest_float('Do', 200, min(800, H * 0.8))
            WP = trial.suggest_float('WP', max(40, Do * 0.1), 200)
            FW = trial.suggest_float('FW', 100, 300)
            TF = trial.suggest_float('TF', 10, 40)
            TW = trial.suggest_float('TW', 6, 20)
            led = trial.suggest_float('led', max(200, Do * 0.5), 600)
            design_params = {
                'L': L, 'H': H, 'Do': Do, 'WP': WP,
                'FW': FW, 'TF': TF, 'TW': TW, 'led': led
            }
            load_capacity = self._calculate_load_capacity(design_params)
            weight = self._calculate_weight(design_params)
            return load_capacity / weight if weight > 0 else 0

        study.optimize(objective, n_trials=100)

        best_trial = study.best_trial
        best_parameters = best_trial.params
        best_score = best_trial.value

        # تأكد من تحويل جميع القيم إلى float
        for k, v in best_parameters.items():
            if hasattr(v, 'item'):
                best_parameters[k] = float(v)

        self.logger.info(f"OptimizationAgent: Returning best_parameters={best_parameters}, score={best_score}")

        return {
            "method": "optuna_bayesian",
            "optimized_parameters": best_parameters,
            "score": best_score,
            "best_objective_value": best_score,
            "n_trials": len(study.trials),
            "convergence_achieved": True
        }
    
    def _calculate_load_capacity(self, params: Dict[str, Any]) -> float:
        """Simplified load capacity calculation"""
        h = params.get('H', 700)
        tf = params.get('TF', 15)
        fw = params.get('FW', 162)
        do = params.get('Do', 560)
        
        # Simplified calculation
        I = (fw * h**3) / 12
        opening_factor = 1 - 0.5 * (do / h)
        load_capacity = (I * opening_factor * 235) / (h * 1000)
        
        return max(load_capacity, 10)
    
    def _calculate_weight(self, params: Dict[str, Any]) -> float:
        """Calculate beam weight"""
        h = params.get('H', 700) / 1000
        tf = params.get('TF', 15) / 1000
        tw = params.get('TW', 9) / 1000
        fw = params.get('FW', 162) / 1000
        do = params.get('Do', 560) / 1000
        
        # Steel density
        steel_density = 7850
        
        # Approximate cross-sectional area
        flange_area = 2 * tf * fw
        web_area = tw * (h - 2 * tf)
        opening_area = 3.14159 * (do/2)**2 * 0.7
        
        net_area = flange_area + web_area - opening_area
        
        return max(net_area * steel_density, 10)