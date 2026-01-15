# Machine Learning-Enhanced Multi-Agent System for Cellular Steel Beam Design

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14-orange.svg)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red.svg)](https://pytorch.org/)

> **A cognitive multi-agent AI system that automates and optimizes cellular steel beam design through predictive analytics, multi-objective optimization, and reinforcement learning.**

## 🌟 Overview

This framework addresses the limitations of traditional cellular beam design by integrating multiple AI techniques into a cohesive, intelligent system. It combines machine learning predictions, Bayesian optimization, reinforcement learning, and natural language processing to deliver optimal structural designs with unprecedented efficiency.

### Key Features

- **🤖 Multi-Agent Architecture**: Specialized agents for prediction, optimization, evaluation, and reporting
- **📊 High-Accuracy Predictions**: R² > 0.98 for elastic and inelastic buckling load predictions
- **⚡ 15-20% Performance Improvement**: Over baseline designs in load-to-weight ratios
- **🔄 Reinforcement Learning**: Autonomous design refinement through PPO algorithm
- **📝 Automated Documentation**: Natural language technical report generation
- **🎯 Multi-Objective Optimization**: Balances capacity, weight, and cost constraints
- **💾 Memory Systems**: Episodic, semantic, and procedural memory for continuous learning

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Multi-Agent Framework                   │
├─────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Prediction  │  │ Optimization │  │  Evaluation  │  │
│  │    Agent     │→ │    Agent     │→ │    Agent     │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│         ↓                  ↓                  ↓          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  RL Agent    │  │ LLM Agent    │  │   Memory     │  │
│  │    (PPO)     │  │  (Llama3)    │  │   Manager    │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## 📦 Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM (16GB recommended)

### Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/cellular-beam-ai.git
cd cellular-beam-ai

# Create virtual environment
conda create -n cellular_beam python=3.10
conda activate cellular_beam

# Install dependencies
pip install -r requirements.txt

# Run the system
python main.py
```

### Dependencies

```
# Core ML Libraries
scikit-learn==1.3.2
xgboost==2.0.1
lightgbm==4.1.0
catboost==1.2.2
tensorflow==2.14.0
torch==2.1.0

# Optimization & RL
optuna==3.4.0
stable-baselines3==2.1.0
gymnasium==0.29.1

# Multi-Agent Framework
langgraph==0.1.12
langchain==0.0.352
transformers==4.35.2

# Data Processing
pandas==2.1.3
numpy==1.25.2
matplotlib==3.8.2
seaborn==0.13.0

# Engineering Tools
opencv-python==4.8.1.78
pytesseract==0.3.10
```

## 🚀 Usage

### Basic Prediction

```python
from agents import EnhancedPredictionAgent

# Initialize prediction agent
predictor = EnhancedPredictionAgent()

# Load your data
predictor.load_data("data/elastic_dataset.csv")

# Train models
predictor.train_models()

# Make predictions
design_params = {
    'L': 6000,      # Beam length (mm)
    'H': 600,       # Beam height (mm)
    'Do': 400,      # Opening diameter (mm)
    'WP': 150,      # Web post width (mm)
    'bf': 200,      # Flange width (mm)
    'tf': 15,       # Flange thickness (mm)
    'tw': 10,       # Web thickness (mm)
    'Led': 300      # End distance (mm)
}

prediction = predictor.predict(design_params)
print(f"Predicted elastic load: {prediction['wcr']:.2f} kN/m")
```

### Design Optimization

```python
from agents import OptimizationAgent

# Initialize optimizer
optimizer = OptimizationAgent()

# Define constraints
constraints = {
    'min_safety_factor': 1.5,
    'max_deflection': 'L/250',
    'steel_grade': 'S355'
}

# Run optimization
optimal_design = optimizer.optimize(
    objective='load_to_weight',
    constraints=constraints,
    n_trials=200
)

print(f"Optimal design parameters: {optimal_design}")
```

### Reinforcement Learning Training

```python
from agents import RLAgent
from environment import CellularBeamEnvironment

# Initialize environment and agent
env = CellularBeamEnvironment()
rl_agent = RLAgent(env)

# Train the agent
rl_agent.train(total_timesteps=100000)

# Use trained policy for optimization
optimized_design = rl_agent.optimize_design(initial_design)
```

### Automated Report Generation

```python
from agents import Llama3Agent

# Initialize LLM agent
llm_agent = Llama3Agent()

# Generate technical report
report = llm_agent.generate_report(
    design_results=optimal_design,
    predictions=prediction,
    evaluation_metrics=metrics
)

# Save report
with open('technical_report.md', 'w') as f:
    f.write(report)
```

## 📊 Dataset Information

The framework uses two comprehensive datasets:

- **Elastic Buckling Dataset**: 3,645 samples of critical elastic loads (w<sub>cr</sub>)
- **Inelastic Buckling Dataset**: 78,390 samples of ultimate loads (w<sub>max</sub>)

### Input Features

| Feature | Description | Unit |
|---------|-------------|------|
| L | Beam span length | mm |
| H | Total beam height | mm |
| b<sub>f</sub> | Flange width | mm |
| t<sub>f</sub> | Flange thickness | mm |
| t<sub>w</sub> | Web thickness | mm |
| D<sub>o</sub> | Opening diameter | mm |
| WP | Web-post width | mm |
| L<sub>ed</sub> | Opening end distance | mm |
| F<sub>y</sub> | Steel yield stress* | MPa |

*Only for inelastic dataset

## 🏛️ System Components

### 1. Prediction Agent (EnhancedPredictionAgent)
- Ensemble of 7 ML models (XGBoost, LightGBM, CatBoost, SVR, Random Forest, KNN, ElasticNet)
- Automated feature engineering
- SHAP-based interpretability
- Uncertainty quantification

### 2. Optimization Agent
- Bayesian optimization (Optuna TPE)
- Multi-objective optimization
- Engineering constraint handling
- Design space exploration

### 3. Reinforcement Learning Agent (RLAgent)
- Proximal Policy Optimization (PPO)
- Custom Gymnasium environment
- Sequential decision-making
- Adaptive learning strategies

### 4. Evaluation Agent
- Prediction quality assessment
- Confidence level analysis
- Performance tracking
- Statistical validation

### 5. LLM Agent (Llama3Agent)
- Natural language interface
- Automated technical reporting
- Interactive Q&A system
- Design insight generation

### 6. Memory Manager
- Episodic memory (design experiences)
- Semantic memory (engineering principles)
- Procedural memory (optimization workflows)
- Knowledge consolidation

### 7. Drawing Processor
- OCR-based variable detection
- Multi-language support (EN/AR)
- Template creation and reuse
- Automated parameter extraction

## 📈 Workflows

### Analysis Pipeline
1. Load design parameters
2. Predict buckling loads
3. Evaluate safety factors
4. Generate technical report

### Optimization Pipeline
1. Define objectives and constraints
2. Run Bayesian optimization
3. Apply reinforcement learning
4. Compare and integrate solutions
5. Generate recommendations

### Training Pipeline
1. Load and preprocess data
2. Train prediction models
3. Evaluate model performance
4. Store knowledge in memory

## 🔬 Research Highlights

This framework represents significant contributions to structural engineering AI:

- **First integrated multi-agent system** for cellular beam design
- **Novel RL application** to structural optimization
- **Automated technical documentation** using LLMs
- **Comprehensive validation** against Eurocode 3 standards
- **Multiple ML models** systematically compared and integrated
- **Multi-objective optimization** with engineering constraints


## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset provided by Rajana & Tsavdaridis (2020, 2021)
- Built using Anthropic's Claude for development assistance
- Inspired by advances in multi-agent systems and structural engineering AI

## 📧 Contact

**Project Maintainer**: Ahmed Abdulghany
- Email: ahmedabdulghany7@gmail.com
- GitHub: [@ahmedabdulghany](https://github.com/ahmedabdulghany)
- LinkedIn: [Ahmed Abdulghany](https://www.linkedin.com/in/ahmedabdulghany/)

---

**⚠️ Disclaimer**: This framework is intended for research and educational purposes. All designs should be verified by qualified structural engineers before implementation in real-world applications.
