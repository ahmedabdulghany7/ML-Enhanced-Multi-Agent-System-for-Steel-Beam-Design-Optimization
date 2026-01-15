import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, Tuple
import logging

class CellularBeamEnvironment(gym.Env):
    """Reinforcement Learning environment for cellular beam optimization"""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        
        self.config = config or {}
        self.logger = logging.getLogger("CellularBeamEnv")
        
        # Define action space (design parameter adjustments)
        # Actions: [ΔL, ΔH, ΔDo, ΔWP, ΔFW, ΔTF, ΔTW, Δled]
        self.action_space = spaces.Box(
            low=-0.1,   # -10% change
            high=0.1,   # +10% change
            shape=(8,), # 8 design parameters
            dtype=np.float32
        )
        
        # Define observation space (current design state + performance metrics)
        # State: [L, H, Do, WP, FW, TF, TW, led, elastic_load, inelastic_load, buckling_load, weight, cost]
        self.observation_space = spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(13,),
            dtype=np.float32
        )
        
        # Design parameter bounds
        self.param_bounds = {
            'L': (3000, 12000),    # Length (mm)
            'H': (400, 1200),      # Height (mm)
            'Do': (200, 800),      # Opening diameter (mm)
            'WP': (40, 200),       # Web post width (mm)
            'FW': (100, 300),      # Flange width (mm)
            'TF': (10, 40),        # Flange thickness (mm)
            'TW': (6, 20),         # Web thickness (mm)
            'led': (200, 600)      # Opening lateral distance (mm)
        }
        
        # Initialize state
        self.current_state = None
        self.episode_length = 0
        self.max_episode_length = 50
        self.best_reward = -np.inf
        self.initial_design = None
        
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state"""
        
        super().reset(seed=seed)
        
        # Generate random initial design or use provided design
        if options and "initial_design" in options:
            initial_params = options["initial_design"]
        else:
            initial_params = self._generate_random_design()
        
        self.initial_design = initial_params.copy()
        self.current_state = self._design_to_state(initial_params)
        self.episode_length = 0
        self.best_reward = -np.inf
        
        return self.current_state, {"initial_design": initial_params}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment"""
        
        # Apply action to current design
        new_design = self._apply_action(self.current_state, action)
        
        # Ensure design is within bounds
        new_design = self._enforce_bounds(new_design)
        
        # Calculate new state
        new_state = self._design_to_state(new_design)
        
        # Calculate reward
        reward = self._calculate_reward(new_state, self.current_state)
        
        # Update state
        self.current_state = new_state
        self.episode_length += 1
        
        # Check if episode is done
        terminated = False
        truncated = self.episode_length >= self.max_episode_length
        
        # Check for early termination conditions
        if self._is_design_invalid(new_design):
            terminated = True
            reward = -100  # Large penalty for invalid design
        
        # Update best reward
        if reward > self.best_reward:
            self.best_reward = reward
        
        info = {
            "design_parameters": new_design,
            "episode_length": self.episode_length,
            "best_reward": self.best_reward,
            "design_valid": not terminated
        }
        
        return self.current_state, reward, terminated, truncated, info
    
    def _generate_random_design(self) -> Dict[str, float]:
        """Generate random initial design within bounds"""
        
        design = {}
        for param, (min_val, max_val) in self.param_bounds.items():
            design[param] = np.random.uniform(min_val, max_val)
        
        # Ensure geometric constraints
        design['Do'] = min(design['Do'], design['H'] * 0.8)  # Opening < 80% of height
        design['WP'] = max(design['WP'], design['Do'] * 0.1)  # Web post > 10% of opening
        design['led'] = max(design['led'], design['Do'] * 0.5)  # Lateral distance > 50% of opening
        
        return design
    
    def _apply_action(self, current_state: np.ndarray, action: np.ndarray) -> Dict[str, float]:
        """Apply RL action to current design parameters"""
        
        # Extract current design parameters from state
        param_names = list(self.param_bounds.keys())
        current_design = {}
        
        for i, param in enumerate(param_names):
            current_design[param] = current_state[i]
        
        # Apply relative changes
        new_design = {}
        for i, param in enumerate(param_names):
            current_value = current_design[param]
            change_ratio = action[i]  # -0.1 to +0.1
            new_value = current_value * (1 + change_ratio)
            new_design[param] = new_value
        
        return new_design
    
    def _enforce_bounds(self, design: Dict[str, float]) -> Dict[str, float]:
        """Ensure design parameters are within valid bounds"""
        
        bounded_design = {}
        
        for param, value in design.items():
            if param in self.param_bounds:
                min_val, max_val = self.param_bounds[param]
                bounded_design[param] = np.clip(value, min_val, max_val)
            else:
                bounded_design[param] = value
        
        # Enforce geometric constraints
        bounded_design['Do'] = min(bounded_design['Do'], bounded_design['H'] * 0.8)
        bounded_design['WP'] = max(bounded_design['WP'], bounded_design['Do'] * 0.1)
        bounded_design['led'] = max(bounded_design['led'], bounded_design['Do'] * 0.5)
        
        return bounded_design
    
    def _design_to_state(self, design: Dict[str, float]) -> np.ndarray:
        """Convert design parameters to state vector"""
        
        # Extract basic parameters
        param_names = list(self.param_bounds.keys())
        state = [design[param] for param in param_names]
        
        # Calculate performance metrics
        elastic_load = self._calculate_elastic_load(design)
        inelastic_load = self._calculate_inelastic_load(design)
        buckling_load = self._calculate_buckling_load(design)
        weight = self._calculate_weight(design)
        cost = self._calculate_cost(design)
        
        # Append performance metrics to state
        state.extend([elastic_load, inelastic_load, buckling_load, weight, cost])
        
        return np.array(state, dtype=np.float32)
    
    def _calculate_reward(self, new_state: np.ndarray, old_state: np.ndarray) -> float:
        """Calculate reward for the transition"""
        
        # Extract performance metrics from states
        new_elastic = new_state[8]
        new_inelastic = new_state[9]
        new_buckling = new_state[10]
        new_weight = new_state[11]
        new_cost = new_state[12]
        
        old_elastic = old_state[8]
        old_inelastic = old_state[9]
        old_buckling = old_state[10]
        old_weight = old_state[11]
        old_cost = old_state[12]
        
        # Multi-objective reward function
        reward = 0.0
        
        # Reward for improved load capacity (most important)
        min_load_new = min(new_elastic, new_inelastic, new_buckling)
        min_load_old = min(old_elastic, old_inelastic, old_buckling)
        
        load_improvement = (min_load_new - min_load_old) / max(min_load_old, 1.0)
        reward += 100 * load_improvement  # High weight for load capacity
        
        # Reward for weight reduction
        weight_improvement = (old_weight - new_weight) / max(old_weight, 1.0)
        reward += 20 * weight_improvement
        
        # Reward for cost reduction
        cost_improvement = (old_cost - new_cost) / max(old_cost, 1.0)
        reward += 15 * cost_improvement
        
        # Penalty for very large changes (encourage smooth optimization)
        param_changes = np.abs(new_state[:8] - old_state[:8]) / (old_state[:8] + 1e-6)
        large_change_penalty = -5 * np.sum(param_changes > 0.05)  # Penalty for >5% changes
        reward += large_change_penalty
        
        # Bonus for balanced design (elastic and inelastic loads close)
        load_balance = abs(new_elastic - new_inelastic) / max(new_elastic, new_inelastic, 1.0)
        balance_bonus = 10 * (1 - load_balance)  # Higher bonus for balanced design
        reward += balance_bonus
        
        return reward
    
    def _is_design_invalid(self, design: Dict[str, float]) -> bool:
        """Check if design violates structural constraints"""
        
        # Check geometric feasibility
        if design['Do'] >= design['H']:  # Opening cannot be larger than beam height
            return True
        
        if design['WP'] < design['Do'] * 0.05:  # Web post too small
            return True
        
        if design['TF'] > design['H'] * 0.2:  # Flange too thick relative to height
            return True
        
        if design['TW'] > design['TF']:  # Web thicker than flange
            return True
        
        # Check load capacity constraints
        elastic_load = self._calculate_elastic_load(design)
        if elastic_load < 10:  # Minimum viable load capacity
            return True
        
        return False
    
    def _calculate_elastic_load(self, design: Dict[str, float]) -> float:
        """Simplified elastic load calculation"""
        h = design['H']
        tf = design['TF']
        tw = design['TW']
        fw = design['FW']
        do = design['Do']
        
        # Moment of inertia with opening effect
        I_gross = (fw * h**3) / 12 - ((fw - tw) * (h - 2*tf)**3) / 12
        opening_ratio = do / h
        I_net = I_gross * (1 - 0.6 * opening_ratio)
        
        # Elastic load (simplified)
        elastic_load = (I_net * 235) / (h * 1000)  # Simplified formula
        
        return max(elastic_load, 1.0)
    
    def _calculate_inelastic_load(self, design: Dict[str, float]) -> float:
        """Simplified inelastic load calculation"""
        elastic_load = self._calculate_elastic_load(design)
        
        # Inelastic load is typically 1.2-1.8 times elastic load
        h = design['H']
        tf = design['TF']
        tw = design['TW']
        
        # Plastic section modulus factor
        plastic_factor = 1.2 + 0.3 * (tf / tw)  # Higher for thicker flanges
        opening_ratio = design['Do'] / h
        plastic_factor *= (1 - 0.3 * opening_ratio)  # Reduced by openings
        
        inelastic_load = elastic_load * plastic_factor
        
        return max(inelastic_load, elastic_load)
    
    def _calculate_buckling_load(self, design: Dict[str, float]) -> float:
        """Simplified buckling load calculation"""
        elastic_load = self._calculate_elastic_load(design)
        
        # Buckling is typically between elastic and inelastic
        h = design['H']
        tw = design['TW']
        l = design['L']
        
        # Slenderness effects
        web_slenderness = h / tw
        beam_slenderness = l / h
        
        buckling_factor = 0.9 - 0.005 * web_slenderness - 0.01 * beam_slenderness
        buckling_factor = max(buckling_factor, 0.6)  # Minimum factor
        
        # Opening effects
        opening_ratio = design['Do'] / h
        buckling_factor *= (1 - 0.4 * opening_ratio)
        
        buckling_load = elastic_load * buckling_factor
        
        return max(buckling_load, elastic_load * 0.5)
    
    def _calculate_weight(self, design: Dict[str, float]) -> float:
        """Calculate beam weight per unit length"""
        h = design['H'] / 1000  # Convert to meters
        tf = design['TF'] / 1000
        tw = design['TW'] / 1000
        fw = design['FW'] / 1000
        do = design['Do'] / 1000
        
        # Steel density
        steel_density = 7850  # kg/m³
        
        # Cross-sectional area
        flange_area = 2 * tf * fw
        web_area = tw * (h - 2 * tf)
        opening_area = np.pi * (do/2)**2 * 0.7  # Account for web posts
        
        net_area = flange_area + web_area - opening_area
        weight_per_meter = net_area * steel_density
        
        return max(weight_per_meter, 10)
    
    def _calculate_cost(self, design: Dict[str, float]) -> float:
        """Simplified cost calculation"""
        weight = self._calculate_weight(design)
        
        # Cost factors
        material_cost_per_kg = 2.5  # USD per kg
        fabrication_complexity = 1.3  # 30% increase for cellular beams
        
        # Opening complexity
        opening_ratio = design['Do'] / design['H']
        complexity_factor = 1 + 0.5 * opening_ratio
        
        total_cost = weight * material_cost_per_kg * fabrication_complexity * complexity_factor
        
        return max(total_cost, 50)