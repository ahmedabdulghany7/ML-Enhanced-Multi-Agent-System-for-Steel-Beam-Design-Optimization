import torch
from diffusers import StableDiffusionXLPipeline
import PIL.Image
from typing import Dict, Any, List
import logging
import os

class BridgeImageGenerator:
    """Generate bridge design images using local Stable Diffusion XL model"""
    
    def __init__(self):
        self.logger = logging.getLogger("BridgeImageGenerator")
        self.model_id = None
        self.pipe = None
        self.logger.warning("Image generation is temporarily disabled.")
        # self._initialize_model()  # Disabled for now
    
    def _initialize_model(self):
        """Initialize the Stable Diffusion XL model from local path"""
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.logger.info(f"Initializing Stable Diffusion XL model from {self.model_path} on {device}")
            self.pipe = StableDiffusionXLPipeline.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            ).to(device)
            self.logger.info("Stable Diffusion XL model initialized successfully from local path")
        except Exception as e:
            self.logger.error(f"Failed to load Stable Diffusion XL model: {str(e)}")
            self.pipe = None
            self.logger.warning("Image generation disabled due to model loading failure.")
    
    def generate_cellular_beam_design(self, beam_parameters: Dict[str, Any], design_context: str = "") -> List[str]:
        """Generate cellular beam design images (disabled)"""
        self.logger.warning("Image generation is disabled. Returning empty list.")
        return []

    def generate_structural_diagram(self, analysis_results: Dict[str, Any]) -> str:
        """Generate technical structural diagram (disabled)"""
        self.logger.warning("Image generation is disabled. Returning empty string.")
        return ""
    
    def _create_cellular_beam_prompt(self, params: Dict[str, Any], context: str) -> str:
        """Create detailed prompt for cellular beam visualization"""
        length = params.get('L', 4000)
        height = params.get('H', 700)
        opening_diameter = params.get('Do', 560)
        flange_width = params.get('FW', 162)
        
        span_meters = length / 1000
        height_meters = height / 1000
        opening_ratio = opening_diameter / height if height > 0 else 0
        
        prompt = f"""
        Professional architectural technical drawing of a cellular steel beam structure:
        
        - Steel I-beam with circular web openings, length {span_meters:.1f}m, height {height_meters:.1f}m
        - Web openings diameter {opening_diameter}mm with {opening_ratio:.1%} opening ratio
        - Flange width {flange_width}mm, industrial steel construction
        - Technical blueprint style with dimensions, cross-section views
        - Engineering drawing aesthetic, clean lines, professional CAD appearance
        - Side elevation and cross-section detail views
        - Structural steel grey color, white background
        - Include load arrows and support reactions
        - {context}
        
        Style: Technical engineering drawing, architectural blueprint, precise geometry,
        professional construction documentation, high detail, clean minimal design
        """
        return prompt.strip()
    
    def _create_technical_diagram_prompt(self, results: Dict[str, Any]) -> str:
        """Create prompt for technical analysis diagram"""
        elastic_load = results.get('elastic_load_prediction', 0)
        inelastic_load = results.get('inelastic_load_prediction', 0)
        safety_factor = elastic_load / inelastic_load if inelastic_load > 0 else 1
        
        prompt = f"""
        Technical engineering analysis diagram showing:
        
        - Cellular steel beam structural analysis results
        - Load capacity diagram with elastic load {elastic_load:.1f}kN
        - Ultimate load capacity {inelastic_load:.1f}kN
        - Safety factor {safety_factor:.2f} visualization
        - Stress distribution color mapping (blue=low, red=high stress)
        - Deflection curve overlay
        - Critical section analysis at web openings
        - Professional engineering software interface style
        - Clean technical visualization with data labels
        - Grid background, engineering aesthetics
        
        Style: Professional FEA software interface, technical visualization,
        engineering analysis graphics, precise data presentation
        """
        return prompt.strip()
