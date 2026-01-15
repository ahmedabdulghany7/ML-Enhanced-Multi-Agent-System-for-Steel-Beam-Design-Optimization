# Enhanced Structural Design AI System - Gemini + Hugging Face Integration

## 🚀 Overview

Advanced AI-powered structural analysis system for cellular steel beams featuring:

- **Multi-Modal AI Integration**: Gemini 1.5 Flash LLM + Hugging Face Flux image generation
- **Comprehensive Analysis**: Elastic, inelastic, and buckling load predictions
- **Advanced Optimization**: Multi-objective design optimization with RL support
- **Intelligent Memory**: Episodic, semantic, and procedural memory management
- **Interactive Interface**: Streamlit web application with real-time analysis

## 🏗️ System Architecture

```
structural_design_ai/
├── config/           # Configuration and API keys
├── data/            # Datasets and generated content
├── src/             # Core system code
│   ├── agents/      # AI agents (Prediction, Optimization, Gemini, etc.)
│   ├── environments/# RL environments
│   ├── utils/       # Utilities and processors
│   ├── workflows/   # LangGraph workflows
│   └── main.py      # Main entry point
├── streamlit_app/   # Web interface
├── notebooks/       # Analysis notebooks
└── tests/          # Test suites
```

## ⚡ Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repository-url>
cd structural_design_ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. API Keys Setup

Create `.env` file:
```bash
GEMINI_API_KEY=your_gemini_api_key_here
HUGGINGFACE_TOKEN=your_huggingface_token_here
```

### 3. Run Analysis

**Command Line:**
```bash
# Analyze beam design
python src/main.py --mode analyze --design example_design.json

# Run optimization
python src/main.py --mode optimize

# Train models
python src/main.py --mode train
```

**Web Interface:**
```bash
streamlit run streamlit_app/app.py
```

## 🧠 Core Features

### 1. Multi-Agent Analysis System

- **Prediction Agent**: XGBoost + Neural Network models for load predictions
- **Evaluation Agent**: Model performance assessment with SHAP explanations
- **Design Optimization Agent**: Multi-objective optimization with image generation
- **Classical Optimization Agent**: Mathematical optimization (Optuna-based)
- **RL Agent**: Reinforcement learning optimization (PPO)
- **Gemini Agent**: Natural language processing and intelligent insights

### 2. Advanced Memory Management

```python
# Episodic Memory - Experiences and events
memory_manager.store_episodic(agent="PredictionAgent", experience={
    "analysis_type": "cellular_beam_analysis",
    "design_parameters": {...},
    "predictions": {...}
})

# Semantic Memory - Facts and knowledge
memory_manager.store_semantic(key="optimal_design_pattern", knowledge={
    "optimal_parameters": {...},
    "performance_metrics": {...}
})

# Procedural Memory - Skills and procedures
memory_manager.store_procedural(procedure="optimization_strategy", procedure={
    "steps": [...],
    "success_rate": 0.85
})
```

### 3. LangGraph Workflow

```python
# Initialize workflow
workflow = CellularBeamAnalysisWorkflow(config)

# Run comprehensive analysis
results = await workflow.run_analysis(
    design_parameters={
        "L": 4000, "H": 700, "Do": 560,
        "WP": 160, "FW": 162, "TF": 15, "TW": 9
    },
    user_query="What are the critical design factors?"
)
```

## 📊 Analysis Capabilities

### Load Predictions
- **Elastic Load**: Linear elastic analysis with opening effects
- **Inelastic Load**: Ultimate load capacity with material nonlinearity
- **Buckling Load**: Lateral-torsional and local buckling analysis

### Design Optimization
- **Multi-Objective**: Load capacity, weight, cost optimization
- **Constraint Handling**: Geometric and structural constraints
- **Pareto Solutions**: Multiple optimal design alternatives

### AI-Generated Insights
- **Technical Reports**: Comprehensive engineering reports
- **Design Recommendations**: AI-generated improvement suggestions
- **Visual Design**: Automated structural drawings and diagrams

## 🎨 Image Generation

```python
# Generate cellular beam visualizations
image_generator = BridgeImageGenerator()
images = image_generator.generate_cellular_beam_design(
    beam_parameters={
        "L": 4000, "H": 700, "Do": 560, "FW": 162
    },
    design_context="Optimized for maximum load capacity"
)
```

## 🚀 Deployment

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "streamlit_app/app.py"]
```

### Cloud Deployment

```bash
# Deploy to cloud platform
docker build -t cellular-beam-ai .
docker run -p 8501:8501 --env-file .env cellular-beam-ai
```

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

## 📞 Support

- **Issues**: GitHub Issues
- **Documentation**: `/docs` directory
- **Examples**: `/notebooks` directory

---

**Built with ❤️ for the structural engineering community**