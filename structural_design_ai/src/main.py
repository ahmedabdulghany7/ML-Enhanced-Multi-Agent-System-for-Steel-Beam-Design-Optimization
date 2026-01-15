import asyncio
import argparse
import json
import logging
import os
import sys
from typing import Dict, Any, Optional
from pathlib import Path
import time

# Import workflow and system components
from src.workflows.langgraph_workflow import CellularBeamAnalysisWorkflow
from config.api_keys import APIKeys
from config.settings import ModelConfig, SystemConfig, ImageGenConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cellular_beam_analysis.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

class CellularBeamAnalysisSystem:
    """Main system class for cellular beam analysis"""
    
    def __init__(self, config_path: Optional[str] = None, model_path: Optional[str] = None):
        self.logger = logging.getLogger("CellularBeamSystem")
        
        # Validate API keys
        try:
            APIKeys.validate_keys()
            self.logger.info("API keys validated successfully")
        except ValueError as e:
            self.logger.error(f"API key validation failed: {e}")
            raise
        
        # Load configuration
        self.model_config = ModelConfig()
        self.system_config = SystemConfig()
        self.image_config = ImageGenConfig()
        
        # Initialize workflow
        workflow_config = {
            "model_config": self.model_config.__dict__,
            "system_config": self.system_config.__dict__,
            "image_config": self.image_config.__dict__
        }
        
        self.workflow = CellularBeamAnalysisWorkflow(workflow_config)
        
        # Ensure required directories exist
        self._create_directories()
        
        # Store model path for prediction
        self.selected_model_path = model_path
        self.logger.info("Cellular Beam Analysis System initialized successfully")
    
    def _create_directories(self):
        """Create necessary directories"""
        directories = [
            "data/raw",
            "data/processed", 
            "data/models",
            "data/generated_images",
            "data/memory",
            "data/rl_logs",
            "logs"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    async def train_models(self, training_data, model_types=None):
        """
        Train models with the provided training data

        Args:
            training_data: Dict containing 'elastic' and 'inelastic' DataFrames
            model_types: List of model types to train (optional)
        """
        try:
            self.logger.info("Starting model training...")

            # Validate training data
            if not isinstance(training_data, dict):
                raise ValueError("training_data must be a dictionary")

            if "elastic" not in training_data or "inelastic" not in training_data:
                raise ValueError("training_data must contain 'elastic' and 'inelastic' keys")

            # Set up the initial state for training
            initial_state = {
                "operation": "training",
                "training_data": training_data,
                "model_types": model_types or ["Elastic Load Prediction", "Inelastic Load Prediction"],
                "agents_completed": [],
                "errors": []
            }

            # Run the training workflow
            result = await self.workflow.train_models(initial_state)

            return result

        except Exception as e:
            self.logger.error(f"Model training failed: {str(e)}")
            return {
                "status": "workflow_failed",
                "error": str(e),
                "agents_completed": [],
                "errors": [str(e)]
            }
    
    async def analyze_beam_design(self, design_parameters: Dict[str, Any], 
                                 user_query: str = "") -> Dict[str, Any]:
        """Analyze a cellular beam design"""
        self.logger.info(f"Starting beam analysis: {design_parameters}")
        try:
            # Validate design parameters
            required_params = ['L', 'H', 'Do', 'WP', 'FW', 'TF', 'TW', 'led']
            missing_params = [p for p in required_params if p not in design_parameters]
            if missing_params:
                # Add default values for missing parameters
                defaults = {
                    'L': 4000, 'H': 700, 'Do': 560, 'WP': 56,
                    'FW': 162, 'led': 488, 'TF': 15, 'TW': 9
                }
                for param in missing_params:
                    if param in defaults:
                        design_parameters[param] = defaults[param]
                        self.logger.warning(f"Using default value for {param}: {defaults[param]}")
            # تحقق من وجود workflow method
            if not hasattr(self.workflow, 'run_analysis'):
                self.logger.error("Workflow method 'run_analysis' not found")
                return {
                    "status": "workflow_failed",
                    "error": "Workflow method 'run_analysis' not implemented",
                    "design_parameters": design_parameters,
                    "user_query": user_query
                }
            # Run analysis workflow مع error handling
            try:
                results = await self.workflow.run_analysis(design_parameters, user_query)
                # تحقق من النتيجة
                if results is None:
                    self.logger.error("Workflow returned None")
                    return {
                        "status": "workflow_failed",
                        "error": "Workflow returned no results",
                        "design_parameters": design_parameters,
                        "user_query": user_query
                    }
            except AttributeError as e:
                self.logger.error(f"Workflow method error: {str(e)}")
                return {
                    "status": "workflow_failed",
                    "error": f"Workflow method not properly implemented: {str(e)}",
                    "design_parameters": design_parameters,
                    "user_query": user_query
                }
            if results.get("status") == "workflow_completed":
                self.logger.info("Beam analysis completed successfully")
            else:
                self.logger.error(f"Beam analysis failed: {results.get('error', 'Unknown error')}")
            return results
        except Exception as e:
            self.logger.error(f"Analysis failed: {str(e)}")
            return {
                "status": "workflow_failed", 
                "error": str(e),
                "design_parameters": design_parameters,
                "user_query": user_query
            }
    
    async def optimize_beam_design(self, initial_design: Dict[str, Any],
                                  optimization_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Optimize a cellular beam design"""
        
        self.logger.info(f"Starting design optimization: {initial_design}")
        
        try:
            # Set default optimization config
            if optimization_config is None:
                optimization_config = {
                    "method": "multi_objective",
                    "objectives": ["maximize_load_capacity", "minimize_weight", "minimize_cost"],
                    "max_iterations": 100,
                    "include_rl": True,
                    "generate_images": True
                }
            
            # Run optimization workflow
            results = await self.workflow.run_optimization(initial_design, optimization_config)
            
            if results.get("status") == "workflow_completed":
                self.logger.info("Design optimization completed successfully")
            else:
                self.logger.error(f"Design optimization failed: {results.get('error', 'Unknown error')}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Optimization failed: {str(e)}")
            return {"error": str(e), "status": "failed"}

def parse_arguments():
    """Parse command line arguments"""
    
    parser = argparse.ArgumentParser(description="Cellular Beam Analysis System")
    
    parser.add_argument("--mode", choices=["train", "analyze", "optimize", "interactive"],
                       default="interactive", help="Operation mode")
    
    parser.add_argument("--elastic-data", type=str, 
                       default="data/raw/CellularBeamsElastic.csv",
                       help="Path to elastic beam data CSV")
    
    parser.add_argument("--inelastic-data", type=str,
                       default="data/raw/CellularBeamsInelastic.csv", 
                       help="Path to inelastic beam data CSV")
    
    parser.add_argument("--design", type=str,
                       help="Path to JSON file with design parameters")
    
    parser.add_argument("--query", type=str, default="",
                       help="User query for analysis")
    
    parser.add_argument("--output", type=str, default="results.json",
                       help="Output file path")
    
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    return parser.parse_args()

async def run_training_mode(system: CellularBeamAnalysisSystem, args):
    """Run training mode"""
    
    print("🔧 Training prediction models...")
    
    results = await system.train_models(args.elastic_data, args.inelastic_data)
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    if results.get("status") == "workflow_completed":
        print("✅ Training completed successfully!")
        print(f"📄 Results saved to: {args.output}")
    else:
        print("❌ Training failed!")
        print(f"Error: {results.get('error', 'Unknown error')}")

async def run_analysis_mode(system: CellularBeamAnalysisSystem, args):
    """Run analysis mode"""
    
    if not args.design:
        # Use default design parameters
        design_parameters = {
            "L": 4000, "H": 700, "Do": 560, "WP": 56,
            "FW": 162, "led": 488, "TF": 15, "TW": 9
        }
        print("📐 Using default design parameters...")
    else:
        # Load design from file
        with open(args.design, 'r') as f:
            design_parameters = json.load(f)
        print(f"📐 Loaded design from: {args.design}")
    
    print("🔍 Analyzing beam design...")
    
    results = await system.analyze_beam_design(design_parameters, args.query)
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    if results.get("status") == "workflow_completed":
        print("✅ Analysis completed successfully!")
        print(f"📄 Results saved to: {args.output}")
        
        # Show key results
        if "prediction_results" in results and "predictions" in results["prediction_results"]:
            predictions = results["prediction_results"]["predictions"]
            print("\n📊 Load Predictions:")
            for load_type, pred_data in predictions.items():
                if isinstance(pred_data, dict) and "value" in pred_data:
                    print(f"  {load_type}: {pred_data['value']:.2f} kN")
        
        if "gemini_response" in results and "recommendations" in results["gemini_response"]:
            recommendations = results["gemini_response"]["recommendations"]
            print(f"\n💡 AI Recommendations ({len(recommendations)} generated):")
            for i, rec in enumerate(recommendations[:3], 1):
                print(f"  {i}. {rec}")
    else:
        print("❌ Analysis failed!")
        print(f"Error: {results.get('error', 'Unknown error')}")

async def run_optimization_mode(system: CellularBeamAnalysisSystem, args):
    """Run optimization mode"""
    
    if not args.design:
        # Use default initial design
        initial_design = {
            "L": 4000, "H": 700, "Do": 560, "WP": 56,
            "FW": 162, "led": 488, "TF": 15, "TW": 9
        }
        print("📐 Using default initial design...")
    else:
        # Load design from file
        with open(args.design, 'r') as f:
            initial_design = json.load(f)
        print(f"📐 Loaded initial design from: {args.design}")
    
    print("🎯 Optimizing beam design...")
    
    results = await system.optimize_beam_design(initial_design)
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    if results.get("status") == "workflow_completed":
        print("✅ Optimization completed successfully!")
        print(f"📄 Results saved to: {args.output}")
        
        # Show optimization results
        if "synthesis_results" in results and "best_solution" in results["synthesis_results"]:
            best_solution = results["synthesis_results"]["best_solution"]
            print(f"\n🎯 Best Solution Method: {best_solution['method']}")
            if "parameters" in best_solution:
                print("📐 Optimized Parameters:")
                for param, value in best_solution["parameters"].items():
                    initial_val = initial_design.get(param, value)
                    change = value - initial_val
                    print(f"  {param}: {value:.1f} mm ({change:+.1f})")
    else:
        print("❌ Optimization failed!")
        print(f"Error: {results.get('error', 'Unknown error')}")

def run_interactive_mode():
    """Run interactive mode"""
    
    print("🎮 Interactive mode - Use Streamlit interface")
    print("Run: streamlit run streamlit_app/app.py")

async def main():
    """Main entry point"""
    
    args = parse_arguments()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    print("🏗️  Cellular Beam Analysis System")
    print("=" * 50)
    
    try:
        # Initialize system
        system = CellularBeamAnalysisSystem()
        
        # Run based on mode
        if args.mode == "train":
            await run_training_mode(system, args)
        
        elif args.mode == "analyze":
            await run_analysis_mode(system, args)
        
        elif args.mode == "optimize":
            await run_optimization_mode(system, args)
        
        elif args.mode == "interactive":
            run_interactive_mode()
        
        else:
            print(f"❌ Unknown mode: {args.mode}")
            return 1
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⏹️  Operation cancelled by user")
        return 1
        
    except Exception as e:
        print(f"❌ System error: {str(e)}")
        logging.getLogger().error(f"System error: {str(e)}", exc_info=True)
        return 1

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)