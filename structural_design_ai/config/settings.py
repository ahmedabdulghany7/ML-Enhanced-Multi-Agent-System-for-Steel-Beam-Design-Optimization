import os
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class ModelConfig:
    prediction_model: str = "xgboost"
    optimization_method: str = "optuna"
    rl_algorithm: str = "ppo"
    max_iterations: int = 100
    random_state: int = 42
    
    # New: Cellular beam specific
    elastic_model_type: str = "xgboost"  # For elastic load prediction
    inelastic_model_type: str = "neural_network"  # For inelastic load prediction
    buckling_model_type: str = "ensemble"  # For buckling prediction

@dataclass
class SystemConfig:
    data_path: str = "data/"
    models_path: str = "data/models/"
    images_path: str = "data/generated_images/"
    max_concurrent_agents: int = 4
    logging_level: str = "INFO"
    
    # Memory settings
    memory_size: int = 1000
    memory_type: str = "episodic"  # episodic, semantic, procedural

@dataclass
class ImageGenConfig:
    model_name: str = "Flux.1-dev"  # Hugging Face model
    image_size: tuple = (1024, 768)
    num_inference_steps: int = 20
    guidance_scale: float = 7.5