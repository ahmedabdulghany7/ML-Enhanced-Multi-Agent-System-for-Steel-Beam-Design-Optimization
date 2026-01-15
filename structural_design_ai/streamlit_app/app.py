import streamlit as st
import asyncio
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import os
import sys
from pathlib import Path
import time
import math
from typing import Dict, Any
import traceback

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Page configuration
st.set_page_config(
    page_title="Cellular Beam Analysis AI",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2a5298;
        margin: 0.5rem 0;
    }
    
    .success-msg {
        background: #d4edda;
        color: #155724;
        padding: 0.75rem;
        border-radius: 5px;
        border: 1px solid #c3e6cb;
    }
    
    .error-msg {
        background: #f8d7da;
        color: #721c24;
        padding: 0.75rem;
        border-radius: 5px;
        border: 1px solid #f5c6cb;
    }
    
    .viz-tabs {
        background: #f8f9fa;
        padding: 0.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'system' not in st.session_state:
    st.session_state.system = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'optimization_results' not in st.session_state:
    st.session_state.optimization_results = None
if 'standalone_analysis_results' not in st.session_state:
    st.session_state.standalone_analysis_results = None

@st.cache_resource
def initialize_system():
    """Initialize the analysis system"""
    try:
        # Import with proper error handling
        try:
            from src.main import CellularBeamAnalysisSystem
        except ImportError:
            # Fallback - try importing from main.py directly
            from main import CellularBeamAnalysisSystem
        
        # Initialize with model path if selected
        model_path = st.session_state.get("selected_model_path", None)
        return CellularBeamAnalysisSystem(model_path=model_path)
        
    except Exception as e:
        st.error(f"Failed to initialize system: {str(e)}")
        st.error(f"Traceback: {traceback.format_exc()}")
        return None

def calculate_design_metrics_fallback(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate design metrics using the exact same formulas as the original project"""
    try:
        # Ensure all required parameters are present with defaults
        default_params = {
            'L': 4000, 'H': 700, 'Do': 560, 'WP': 56,
            'FW': 162, 'led': 488, 'TF': 15, 'TW': 9
        }
        
        # Merge with provided parameters
        complete_params = {**default_params, **parameters}
        
        # Extract parameters
        h = complete_params.get('H', 700)
        tf = complete_params.get('TF', 15)
        tw = complete_params.get('TW', 9)
        fw = complete_params.get('FW', 162)
        do = complete_params.get('Do', 560)
        
        # Calculate load capacity (simplified)
        I = (fw * h**3) / 12 - ((fw - tw) * (h - 2*tf)**3) / 12
        opening_ratio = do / h
        reduction_factor = 1 - 0.5 * opening_ratio
        load_capacity = (I * reduction_factor * 235) / (h * 1000)
        load_capacity = max(load_capacity, 10)
        
        # Calculate weight
        h_m = h / 1000
        tf_m = tf / 1000
        tw_m = tw / 1000
        fw_m = fw / 1000
        do_m = do / 1000
        
        steel_density = 7850
        flange_area = 2 * tf_m * fw_m
        web_area = tw_m * (h_m - 2 * tf_m)
        opening_area = 3.14159 * (do_m/2)**2 * 0.7
        
        net_area = flange_area + web_area - opening_area
        weight = max(net_area * steel_density, 10)
        
        # Calculate cost
        material_cost_per_kg = 2.5
        fabrication_complexity = 1.2
        opening_ratio = do / h
        complexity_factor = 1 + 0.5 * opening_ratio
        cost = max(weight * material_cost_per_kg * fabrication_complexity * complexity_factor, 50)
        
        # Calculate performance
        performance = load_capacity / weight if weight > 0 else 0
        
        return {
            "load_capacity": {"value": load_capacity, "unit": "kN"},
            "weight": {"value": weight, "unit": "kg/m"},
            "cost": {"value": cost, "unit": "$/m"},
            "performance": {"value": performance, "unit": "kN/kg"},
            "strength_to_weight_ratio": {"value": load_capacity / weight if weight > 0 else 0, "unit": "kN/kg"},
            "cost_efficiency": {"value": load_capacity / cost if cost > 0 else 0, "unit": "kN/$"}
        }
        
    except Exception as e:
        return {
            "load_capacity": {"value": 0, "unit": "kN"},
            "weight": {"value": 0, "unit": "kg/m"},
            "cost": {"value": 0, "unit": "$/m"},
            "performance": {"value": 0, "unit": "kN/kg"},
            "strength_to_weight_ratio": {"value": 0, "unit": "kN/kg"},
            "cost_efficiency": {"value": 0, "unit": "kN/$"},
            "error": str(e)
        }

def display_standalone_analysis_results(metrics: Dict[str, Any]):
    """Display standalone analysis results in the same format as the original project"""
    
    st.markdown("""
    <div class="main-header">
        <h1>📊 Standalone Analysis Results</h1>
        <p>🏗️ Design Performance Metrics (Fallback)</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display metrics in 3-column layout
    col1, col2, col3 = st.columns(3)
    
    with col1:
        load_cap = metrics.get('load_capacity', {})
        weight_val = metrics.get('weight', {})
        
        if isinstance(load_cap, dict):
            st.metric("🚀 Load Capacity", f"{load_cap.get('value', 0):.2f} {load_cap.get('unit', 'kN')}")
        else:
            st.metric("🚀 Load Capacity", f"{load_cap:.2f} kN")
        
        if isinstance(weight_val, dict):
            st.metric("⚖️ Weight", f"{weight_val.get('value', 0):.2f} {weight_val.get('unit', 'kg/m')}")
        else:
            st.metric("⚖️ Weight", f"{weight_val:.2f} kg/m")
            
    with col2:
        cost_val = metrics.get('cost', {})
        perf_val = metrics.get('performance', {})
        
        if isinstance(cost_val, dict):
            st.metric("💰 Cost", f"${cost_val.get('value', 0):.2f} {cost_val.get('unit', '/m')}")
        else:
            st.metric("💰 Cost", f"${cost_val:.2f}/m")
            
        if isinstance(perf_val, dict):
            st.metric("📈 Performance", f"{perf_val.get('value', 0):.3f} {perf_val.get('unit', 'kN/kg')}")
        else:
            st.metric("📈 Performance", f"{perf_val:.3f}")
            
    with col3:
        sw_ratio = metrics.get('strength_to_weight_ratio', {})
        cost_eff = metrics.get('cost_efficiency', {})
        
        if isinstance(sw_ratio, dict):
            st.metric("💪 Strength/Weight", f"{sw_ratio.get('value', 0):.3f} {sw_ratio.get('unit', 'kN/kg')}")
        else:
            st.metric("💪 Strength/Weight", f"{sw_ratio:.3f}")
            
        if isinstance(cost_eff, dict):
            st.metric("🎯 Cost Efficiency", f"{cost_eff.get('value', 0):.3f} {cost_eff.get('unit', 'kN/$')}")
        else:
            st.metric("🎯 Cost Efficiency", f"{cost_eff:.3f}")

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏗️ Cellular Beam Analysis AI System</h1>
        <p>Advanced multi-agent AI for structural design optimization using Gemini LLM & Reinforcement Learning</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize system
    if st.session_state.system is None:
        with st.spinner("Initializing AI system..."):
            st.session_state.system = initialize_system()
    
    if st.session_state.system is None:
        st.error("❌ Failed to initialize system. Please check the setup and try again.")
        st.info("""
        **Troubleshooting:**
        1. Make sure all required dependencies are installed
        2. Check that the project structure is correct
        3. Verify API keys are properly configured
        4. Ensure the main.py file is accessible
        """)
        return
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Control Panel")
        
        # --- شرح مبسط للخطوات ---
        st.markdown("""
        ### 📝 **How to Use the System**
        1. **🔧 Training:** Train the models on your own data first (or use the default dataset)
        2. **🔍 Analysis:** Enter the design parameters to get predictions and smart analysis
        3. **🎯 Optimization:** Improve the design based on your goals
        4. **📊 Results Explorer:** Review and explore previous results
        """, unsafe_allow_html=True)
        
        # Model file picker
        st.subheader("🗂️ Model Selection")
        model_files = []
        models_dir = project_root / "data" / "models"
        if models_dir.exists():
            model_files = [f for f in models_dir.glob("*.joblib")]
        
        model_file_names = [str(f.name) for f in model_files]
        selected_model = st.selectbox(
            "Select Model File (for prediction)",
            ["(Auto)"] + model_file_names,
            index=0
        )
        
        if selected_model != "(Auto)":
            st.session_state.selected_model_path = str(models_dir / selected_model)
        else:
            st.session_state.selected_model_path = None
        
        # --- ترتيب الـ modes ---
        mode = st.selectbox(
            "Select Operation Mode",
            ["🔍 Analysis", "🎯 Optimization", "🔧 Training", "📊 Results Explorer"],
            index=0
        )
        
        st.markdown("---")
        
        # System status
        if st.session_state.system:
            st.success("🤖 System Ready")
            st.info("🧠 Multi-Agent System Active")
        else:
            st.error("❌ System Not Ready")
    
    # Main content based on mode
    if mode == "🔍 Analysis":
        analysis_mode()
    elif mode == "🎯 Optimization":
        optimization_mode()
    elif mode == "🔧 Training":
        training_mode()
    elif mode == "📊 Results Explorer":
        results_explorer_mode()

def analysis_mode():
    """Analysis mode interface - AI-powered analysis only"""
    
    st.header("🔍 Beam Design Analysis")
    
    # AI analysis mode
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📐 Design Parameters")
        
        # Create two columns for parameters
        param_col1, param_col2 = st.columns(2)
        
        with param_col1:
            L = st.number_input("Length (L) [mm]", min_value=3000, max_value=12000, value=4000, step=100)
            H = st.number_input("Height (H) [mm]", min_value=400, max_value=1200, value=700, step=50)
            Do = st.number_input("Opening Diameter (Do) [mm]", min_value=200, max_value=800, value=560, step=20)
            WP = st.number_input("Web Post Width (WP) [mm]", min_value=40, max_value=200, value=56, step=5)
        
        with param_col2:
            FW = st.number_input("Flange Width (FW) [mm]", min_value=100, max_value=300, value=162, step=10)
            led = st.number_input("Opening Distance (led) [mm]", min_value=200, max_value=600, value=488, step=20)
            TF = st.number_input("Flange Thickness (TF) [mm]", min_value=10, max_value=40, value=15, step=1)
            TW = st.number_input("Web Thickness (TW) [mm]", min_value=6, max_value=20, value=9, step=1)
        
        # User query
        st.subheader("❓ Analysis Query")
        user_query = st.text_area(
            "Ask specific questions about the analysis:",
            placeholder="e.g., What are the critical failure modes? How can I improve the design?",
            height=100
        )
        
        # Analysis button
        if st.button("🚀 Run AI Analysis", type="primary", use_container_width=True):
            design_parameters = {
                "L": L, "H": H, "Do": Do, "WP": WP,
                "FW": FW, "led": led, "TF": TF, "TW": TW
            }
            
            run_analysis(design_parameters, user_query)
    
    with col2:
        st.subheader("📊 Design Visualization")
        
        # Enhanced visualization with tabs
        display_beam_visualization(L, H, Do, WP, FW, led, TF, TW)
        
        # Design ratios
        st.subheader("📈 Design Ratios")
        
        opening_ratio = Do / H if H > 0 else 0
        slenderness = L / H if H > 0 else 0
        flange_ratio = TF / TW if TW > 0 else 0
        
        st.metric("Opening Ratio", f"{opening_ratio:.3f}")
        st.metric("Slenderness Ratio", f"{slenderness:.1f}")
        st.metric("Flange/Web Ratio", f"{flange_ratio:.2f}")
    
    # Display AI analysis results
    if st.session_state.analysis_results:
        display_analysis_results(st.session_state.analysis_results)

def optimization_mode():
    """Optimization mode interface"""
    
    st.header("🎯 Design Optimization")
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("📐 Initial Design Parameters")
        
        # Parameters in columns
        param_col1, param_col2 = st.columns(2)
        
        with param_col1:
            L = st.number_input("Length (L) [mm]", min_value=3000, max_value=12000, value=4000, step=100, key="opt_L")
            H = st.number_input("Height (H) [mm]", min_value=400, max_value=1200, value=700, step=50, key="opt_H")
            Do = st.number_input("Opening Diameter (Do) [mm]", min_value=200, max_value=800, value=560, step=20, key="opt_Do")
            WP = st.number_input("Web Post Width (WP) [mm]", min_value=40, max_value=200, value=56, step=5, key="opt_WP")
        
        with param_col2:
            FW = st.number_input("Flange Width (FW) [mm]", min_value=100, max_value=300, value=162, step=10, key="opt_FW")
            led = st.number_input("Opening Distance (led) [mm]", min_value=200, max_value=600, value=488, step=20, key="opt_led")
            TF = st.number_input("Flange Thickness (TF) [mm]", min_value=10, max_value=40, value=15, step=1, key="opt_TF")
            TW = st.number_input("Web Thickness (TW) [mm]", min_value=6, max_value=20, value=9, step=1, key="opt_TW")
        
        st.subheader("🎯 Optimization Configuration")
        
        objectives = st.multiselect(
            "Optimization Objectives",
            ["maximize_load_capacity", "minimize_weight", "minimize_cost"],
            default=["maximize_load_capacity", "minimize_weight"]
        )
        
        max_iterations = st.slider("Maximum Iterations", 50, 500, 100)
        include_rl = st.checkbox("Include Reinforcement Learning", value=True)
        generate_images = st.checkbox("Generate Design Images", value=False)  # Disabled by default
        
        if st.button("🚀 Start Optimization", type="primary", use_container_width=True):
            initial_design = {
                "L": L, "H": H, "Do": Do, "WP": WP,
                "FW": FW, "led": led, "TF": TF, "TW": TW
            }
            
            optimization_config = {
                "objectives": objectives,
                "max_iterations": max_iterations,
                "include_rl": include_rl,
                "generate_images": generate_images
            }
            
            run_optimization(initial_design, optimization_config)
    
    with col2:
        st.subheader("📊 Current Design")
        display_beam_visualization(L, H, Do, WP, FW, led, TF, TW)
        
        st.subheader("⚙️ Optimization Methods")
        st.info("""
        **Multi-Agent Optimization**
        - 🧠 Classical Optimization (Optuna)
        - 🤖 Reinforcement Learning (PPO)
        - 🎨 Design Image Generation
        - 💡 AI-Powered Recommendations
        """)
    
    # Display optimization results
    if st.session_state.optimization_results:
        display_optimization_results(st.session_state.optimization_results)

def training_mode():
    """Training mode interface"""
    
    st.header("🔧 Model Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📁 Training Data")
        
        # File uploaders
        elastic_file = st.file_uploader(
            "Upload Elastic Beam Data (CSV)",
            type=['csv'],
            help="CSV file with elastic load data"
        )
        
        inelastic_file = st.file_uploader(
            "Upload Inelastic Beam Data (CSV)", 
            type=['csv'],
            help="CSV file with inelastic/ultimate load data"
        )
        
        # Or use default files
        use_default = st.checkbox("Use Default Dataset", value=True)
        
        if use_default:
            elastic_path = "data/raw/CellularBeamsElastic.csv"
            inelastic_path = "data/raw/CellularBeamsInelastic.csv"
            
            st.info(f"Using default files:\n- {elastic_path}\n- {inelastic_path}")
        
        # Training configuration
        st.subheader("⚙️ Training Configuration")
        
        model_types = st.multiselect(
            "Models to Train",
            ["Elastic Load Prediction", "Inelastic Load Prediction"],
            default=["Elastic Load Prediction", "Inelastic Load Prediction"]
        )
        
        if st.button("🚀 Start Training", type="primary", use_container_width=True):
            if use_default:
                run_training(elastic_path, inelastic_path, model_types)
            elif elastic_file and inelastic_file:
                # Save uploaded files
                elastic_path = save_uploaded_file(elastic_file, "elastic_data.csv")
                inelastic_path = save_uploaded_file(inelastic_file, "inelastic_data.csv")
                run_training(elastic_path, inelastic_path, model_types)
            else:
                st.error("Please upload both data files or use default dataset")
    
    with col2:
        st.subheader("📊 Training Info")
        
        st.info("""
        **Training Process**
        1. 📊 Data preprocessing
        2. 🧠 Model training (Neural Networks)
        3. 📈 Model evaluation
        4. 💾 Model saving
        """)
        
        st.subheader("📋 Expected Data Format")
        
        st.text("Elastic Data Columns:")
        st.code("L, H, Do, WP, FW, led, TF, TW, Elastic Load")
        
        st.text("Inelastic Data Columns:")
        st.code("L, H, Do, WP, FW, Fy, Fu, Epsy, Epsu, led, TF, TW, LI, GI, lpf, Load")

def results_explorer_mode():
    """Results explorer mode"""
    
    st.header("📊 Results Explorer")
    
    # Check for existing results
    if not st.session_state.analysis_results and not st.session_state.optimization_results:
        st.info("No results available. Run analysis or optimization first.")
        return
    
    # Results tabs
    tab1, tab2 = st.tabs(["Analysis Results", "Optimization Results"])
    
    with tab1:
        if st.session_state.analysis_results:
            display_analysis_results(st.session_state.analysis_results)
        else:
            st.info("No analysis results available.")
    
    with tab2:
        if st.session_state.optimization_results:
            display_optimization_results(st.session_state.optimization_results)
        else:
            st.info("No optimization results available.")

# Enhanced visualization functions

def display_beam_visualization(L, H, Do, WP, FW, led, TF, TW):
    """Display beam visualization with multiple view options"""
    
    # Visualization tabs
    st.markdown('<div class="viz-tabs">', unsafe_allow_html=True)
    viz_tabs = st.tabs(["🏗️ Cross-Section", "📏 Side View", "🧱 3D Mesh"])
    st.markdown('</div>', unsafe_allow_html=True)
    
    with viz_tabs[0]:
        create_beam_visualization_cross_section(H, Do, FW, TF)
    
    with viz_tabs[1]:
        create_enhanced_beam_visualization_side(L, H, Do, WP, FW, TF, TW)
    
    with viz_tabs[2]:
        create_beam_mesh_3d(L, H, FW, TF, TW, Do)

def create_beam_visualization_cross_section(H, Do, FW, TF):
    """Cross-sectional 2D visualization of a Cellular I-Beam"""
    fig = go.Figure()

    # Constants
    web_thickness = 12
    x_center, y_center = 0, 0

    # Colors
    steel_blue = "#2E86AB"
    steel_light = "#A23B72"
    steel_dark = "#F18F01"
    opening_color = "#FFFFFF"
    shadow_color = "#E8E8E8"
    text_color = "#2C3E50"
    grid_color = "#F5F7FA"

    # Shadow Offset
    offset = 3

    # Shadows (to add depth)
    for dx, dy in [(offset, -offset)]:
        fig.add_shape(type="rect", x0=-FW/2+dx, y0=H/2-TF+dy, x1=FW/2+dx, y1=H/2+dy,
                      fillcolor=shadow_color, line=dict(width=0), opacity=0.3, layer="below")
        fig.add_shape(type="rect", x0=-FW/2+dx, y0=-H/2+dy, x1=FW/2+dx, y1=-H/2+TF+dy,
                      fillcolor=shadow_color, line=dict(width=0), opacity=0.3, layer="below")
        fig.add_shape(type="rect", x0=-web_thickness/2+dx, y0=-H/2+TF+dy, x1=web_thickness/2+dx, y1=H/2-TF+dy,
                      fillcolor=shadow_color, line=dict(width=0), opacity=0.3, layer="below")

    # Flanges
    fig.add_shape(type="rect", x0=-FW/2, y0=H/2-TF, x1=FW/2, y1=H/2,
                  fillcolor=steel_blue, line=dict(color="#1A5276", width=2))
    fig.add_shape(type="rect", x0=-FW/2, y0=-H/2, x1=FW/2, y1=-H/2+TF,
                  fillcolor=steel_blue, line=dict(color="#1A5276", width=2))

    # Flange highlights
    fig.add_shape(type="rect", x0=-FW/2, y0=H/2-3, x1=FW/2, y1=H/2,
                  fillcolor="#5DADE2", opacity=0.6, line=dict(width=0))
    fig.add_shape(type="rect", x0=-FW/2, y0=-H/2, x1=FW/2, y1=-H/2+3,
                  fillcolor="#5DADE2", opacity=0.6, line=dict(width=0))

    # Web
    fig.add_shape(type="rect", x0=-web_thickness/2, y0=-H/2+TF, x1=web_thickness/2, y1=H/2-TF,
                  fillcolor=steel_light, line=dict(color="#6C3483", width=2))
    fig.add_shape(type="rect", x0=-web_thickness/2, y0=-H/2+TF, x1=-web_thickness/2+2, y1=H/2-TF,
                  fillcolor="#D5A6BD", opacity=0.7, line=dict(width=0))

    # Central opening
    fig.add_shape(type="circle", x0=-Do/2, y0=-Do/2, x1=Do/2, y1=Do/2,
                  fillcolor=opening_color, line=dict(color=steel_dark, width=4))
    fig.add_shape(type="circle", x0=-Do/2+8, y0=-Do/2+8, x1=Do/2-8, y1=Do/2-8,
                  fillcolor="#F8F9FA", opacity=0.5, line=dict(width=0))

    # Annotations
    annotations = [
        dict(x=FW/2 + 40, y=0, text=f"<b>H = {H} mm</b>", showarrow=True, arrowhead=2, arrowcolor=text_color,
             font=dict(size=12, color=text_color, family="Arial Black"), bgcolor="white", bordercolor=text_color, borderwidth=1),
        dict(x=0, y=H/2 + 50, text=f"<b>FW = {FW} mm</b>", showarrow=True, arrowhead=2, arrowcolor=text_color,
             font=dict(size=12, color=text_color, family="Arial Black"), bgcolor="white", bordercolor=text_color, borderwidth=1),
        dict(x=Do/2 + 25, y=-Do/4, text=f"<b>Do = {Do} mm</b>", showarrow=True, arrowhead=2, arrowcolor=steel_dark,
             font=dict(size=12, color=steel_dark, family="Arial Black"), bgcolor="white", bordercolor=steel_dark, borderwidth=1),
        dict(x=FW/2 + 20, y=H/2 - TF/2, text=f"<b>TF = {TF} mm</b>", showarrow=True, arrowhead=2, arrowcolor="#148F77",
             font=dict(size=10, color="#148F77", family="Arial"), bgcolor="white", bordercolor="#148F77", borderwidth=1)
    ]

    fig.update_layout(
        title=dict(
            text="<b>🏗️ Cellular I-Beam Cross-Section</b>",
            x=0.5,                 
            y=0.95,        
            xanchor='center',
            yanchor='top',
            font=dict(
                size=20,
                color='#2C3E50',
                family="Arial Black"
            )
        ),
        annotations=annotations,
        showlegend=False,
        height=500, width=700,
        xaxis=dict(
            title="<b>Width (mm)</b>", scaleanchor="y", scaleratio=1,
            gridcolor=grid_color, zeroline=True, zerolinecolor='#BDC3C7', zerolinewidth=2,
            linecolor='#85929E', linewidth=2, tickfont=dict(size=11, color=text_color)
        ),
        yaxis=dict(
            title="<b>Height (mm)</b>", gridcolor=grid_color,
            zeroline=True, zerolinecolor='#BDC3C7', zerolinewidth=2,
            linecolor='#85929E', linewidth=2, tickfont=dict(size=11, color=text_color)
        ),
        plot_bgcolor='#FBFCFC',
        paper_bgcolor='#F8F9FA',
        margin=dict(l=60, r=60, t=80, b=60)
    )

    st.plotly_chart(fig, use_container_width=True, config={
        'displayModeBar': True,
        'displaylogo': False,
        'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d']
    })

def create_enhanced_beam_visualization_side(L, H, Do, WP, FW, TF, TW):
    """Enhanced 2.5D-style side view of a Cellular I-Beam with visual depth"""
    
    fig = go.Figure()
    
    # Geometry
    flange_thickness = TF
    web_thickness = TW
    beam_top = H / 2
    beam_bottom = -H / 2
    web_top = beam_top - flange_thickness
    web_bottom = beam_bottom + flange_thickness
    num_openings = max(1, int(L // (WP + Do)))
    opening_radius = Do / 2
    spacing = WP + Do
    start_x = -L / 2 + spacing / 2

    # Color scheme
    colors = {
        'flange': '#2980B9',
        'flange_side': '#1F618D',
        'web': '#A23B72',
        'web_side': '#C678A2',
        'opening': '#FFFFFF',
        'ring': '#F39C12',
        'highlight': '#FADBD8',
        'text': '#2C3E50',
        'grid': '#ECF0F1'
    }

    # ---- Drawing ---- #

    # Top flange front face
    fig.add_shape(type="rect", x0=-L/2, y0=web_top, x1=L/2, y1=beam_top,
                  fillcolor=colors['flange'], line=dict(color=colors['flange_side'], width=2))

    # Top flange side (to show depth)
    fig.add_shape(type="rect", x0=-L/2 + 4, y0=web_top + 3, x1=L/2 - 4, y1=beam_top - 3,
                  fillcolor=colors['flange_side'], opacity=0.3, line=dict(width=0))

    # Bottom flange front face
    fig.add_shape(type="rect", x0=-L/2, y0=beam_bottom, x1=L/2, y1=beam_bottom + flange_thickness,
                  fillcolor=colors['flange'], line=dict(color=colors['flange_side'], width=2))

    # Bottom flange side
    fig.add_shape(type="rect", x0=-L/2 + 4, y0=beam_bottom + 3, x1=L/2 - 4, y1=beam_bottom + flange_thickness - 3,
                  fillcolor=colors['flange_side'], opacity=0.3, line=dict(width=0))

    # Web front face
    fig.add_shape(type="rect", x0=-L/2, y0=web_bottom, x1=L/2, y1=web_top,
                  fillcolor=colors['web'], line=dict(color=colors['web_side'], width=2))

    # Web inner highlight
    fig.add_shape(type="rect", x0=-L/2 + 5, y0=web_bottom + 5, x1=L/2 - 5, y1=web_top - 5,
                  fillcolor=colors['web_side'], opacity=0.25, line=dict(width=0))

    # Circular openings (with outline)
    for i in range(num_openings):
        x_open = start_x + i * spacing
        if abs(x_open) < L/2 - opening_radius:  # Make sure opening fits within beam
            fig.add_shape(type="circle",
                          x0=x_open - opening_radius, y0=-opening_radius,
                          x1=x_open + opening_radius, y1=opening_radius,
                          fillcolor=colors['opening'],
                          line=dict(color=colors['ring'], width=3))

    # ---- Annotations ---- #
    annotations = [
        dict(x=L/2 + 50, y=0, text=f"<b>H = {H} mm</b>", showarrow=True, arrowhead=2,
             arrowcolor=colors['text'], font=dict(size=12, color=colors['text']),
             bgcolor="white", bordercolor=colors['text']),
        
        dict(x=0, y=beam_top + 40, text=f"<b>FW = {FW} mm</b>", showarrow=True, arrowhead=2,
             arrowcolor=colors['text'], font=dict(size=12, color=colors['text']),
             bgcolor="white", bordercolor=colors['text']),
        
        dict(x=L/2 - 40, y=beam_bottom - 50, text=f"<b>L = {L} mm</b>", showarrow=False,
             font=dict(size=13, color="#8E44AD", family="Arial Black"),
             bgcolor="#f2eafc", bordercolor="#8E44AD", borderwidth=2),
        
        dict(x=start_x, y=opening_radius + 25, text=f"<b>Do = {Do} mm</b>", showarrow=True, arrowhead=2,
             arrowcolor=colors['ring'], font=dict(size=12, color=colors['ring']),
             bgcolor="white", bordercolor=colors['ring']),
        
        dict(x=-L/2 + spacing/2, y=web_bottom - 40, text=f"<b>WP = {WP} mm</b>", showarrow=False,
             font=dict(size=11, color="#16A085"),
             bgcolor="#E8F8F5", bordercolor="#16A085", borderwidth=1)

    ]

    # ---- Layout ---- #
    fig.update_layout(
        title=dict(
            text="<b>📏 Cellular I-Beam – Side View</b>",
            x=0.5, y=0.95,
            xanchor="center", yanchor="top",
            font=dict(size=20, color=colors['text'], family="Arial Black")
        ),
        annotations=annotations,
        showlegend=False,
        height=500, width=950,
        xaxis=dict(
            title="<b>Length (mm)</b>",
            range=[-L/2 - 100, L/2 + 100],
            showgrid=True, gridcolor=colors['grid'],
            zeroline=True, zerolinecolor='#BDC3C7', zerolinewidth=2,
            linecolor=colors['text'], linewidth=2,
            tickfont=dict(size=11, color=colors['text'])
        ),
        yaxis=dict(
            title="<b>Height (mm)</b>",
            range=[beam_bottom - 80, beam_top + 80],
            showgrid=True, gridcolor=colors['grid'],
            zeroline=True, zerolinecolor='#BDC3C7', zerolinewidth=2,
            linecolor=colors['text'], linewidth=2,
            tickfont=dict(size=11, color=colors['text'])
        ),
        plot_bgcolor='#FBFCFC',
        paper_bgcolor='#F8F9FA',
        margin=dict(l=60, r=60, t=80, b=60)
    )

    st.plotly_chart(fig, use_container_width=True, config={
        'displayModeBar': True,
        'displaylogo': False
    })

def create_beam_mesh_3d(L, H, FW, TF, TW, Do):
    """Render a true 3D mesh of a cellular I-beam using Plotly Mesh3D"""
    
    # Calculate beam geometry
    nx = max(2, int(L / 800))  # Number of openings based on beam length
    spacing = L / (nx + 1)
    radius = Do / 2
    depth = min(200, FW * 0.8)  # Beam depth in Z (visual thickness)
    
    # Beam dimensions
    flange_height = TF
    web_height = H - 2 * TF
    web_center_y = H / 2
    
    # Generate vertices for the I-beam with openings
    vertices = []
    faces = []
    
    # Colors for different parts
    colors = []
    
    # Helper function to add a rectangular section
    def add_rectangle(x_start, x_end, y_start, y_end, z_start, z_end, color_idx):
        base_idx = len(vertices)
        
        # Add 8 vertices for the rectangular prism
        for x in [x_start, x_end]:
            for y in [y_start, y_end]:
                for z in [z_start, z_end]:
                    vertices.append([x, y, z])
                    colors.append(color_idx)
        
        # Add faces (12 triangles for a box)
        box_faces = [
            [0, 1, 2], [1, 3, 2],  # Front face
            [4, 6, 5], [5, 6, 7],  # Back face
            [0, 4, 1], [1, 4, 5],  # Bottom face
            [2, 3, 6], [3, 7, 6],  # Top face
            [0, 2, 4], [2, 6, 4],  # Left face
            [1, 5, 3], [3, 5, 7]   # Right face
        ]
        
        for face in box_faces:
            faces.append([base_idx + face[0], base_idx + face[1], base_idx + face[2]])
    
    # Create top flange
    add_rectangle(-L/2, L/2, web_center_y + web_height/2, web_center_y + web_height/2 + flange_height,
                  -depth/2, depth/2, 0)
    
    # Create bottom flange
    add_rectangle(-L/2, L/2, web_center_y - web_height/2 - flange_height, web_center_y - web_height/2,
                  -depth/2, depth/2, 0)
    
    # Create web sections between openings
    web_thickness_visual = min(TW * 2, depth/3)  # Visual web thickness
    
    # Add web sections
    for i in range(nx + 1):
        if i == 0:
            # First section
            x_start = -L/2
            x_end = -L/2 + spacing/2 - radius
        elif i == nx:
            # Last section
            x_start = -L/2 + i * spacing - spacing/2 + radius
            x_end = L/2
        else:
            # Middle sections
            x_start = -L/2 + i * spacing - spacing/2 + radius
            x_end = -L/2 + (i + 1) * spacing - spacing/2 - radius
        
        if x_end > x_start:  # Only add if there's actual width
            add_rectangle(x_start, x_end, web_center_y - web_height/2, web_center_y + web_height/2,
                          -web_thickness_visual/2, web_thickness_visual/2, 1)
    
    # Create circular opening representations (simplified as polygons)
    for i in range(nx):
        x_center = -L/2 + (i + 1) * spacing - spacing/2
        
        # Create a simplified circular opening as an octagon
        n_sides = 8
        opening_vertices = []
        base_idx = len(vertices)
        
        for j in range(n_sides):
            angle = 2 * math.pi * j / n_sides
            x = x_center + radius * math.cos(angle)
            y = web_center_y + radius * math.sin(angle)
            
            # Front and back vertices
            vertices.append([x, y, -web_thickness_visual/2])
            vertices.append([x, y, web_thickness_visual/2])
            colors.extend([2, 2])  # Opening color
        
        # Add faces for the opening (ring shape)
        for j in range(n_sides):
            next_j = (j + 1) % n_sides
            
            # Front face
            faces.append([base_idx + j*2, base_idx + next_j*2, base_idx + j*2 + 1])
            faces.append([base_idx + next_j*2, base_idx + next_j*2 + 1, base_idx + j*2 + 1])
    
    # Convert to numpy arrays
    vertices = np.array(vertices)
    faces = np.array(faces)
    
    if len(vertices) == 0:
        st.error("Failed to generate 3D mesh")
        return
    
    # Extract coordinates
    x = vertices[:, 0]
    y = vertices[:, 1]
    z = vertices[:, 2]
    
    # Extract triangle indices
    i, j, k = faces[:, 0], faces[:, 1], faces[:, 2]
    
    # Create color array for faces
    face_colors = ['lightsteelblue' if colors[idx] == 0 else 'lightcoral' if colors[idx] == 1 else 'lightyellow' 
                   for idx in i]
    
    # Create the 3D mesh
    fig = go.Figure(data=[
        go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            opacity=0.8,
            color='lightsteelblue',
            flatshading=True,
            name='Cellular I-Beam',
            hoverinfo='skip',
            lighting=dict(
                ambient=0.4,
                diffuse=0.8,
                roughness=0.9,
                specular=0.3,
                fresnel=0.2
            ),
            lightposition=dict(x=100, y=200, z=0)
        )
    ])
    
    # Add annotations
    annotations_3d = [
        dict(
            x=L/2, y=web_center_y + web_height/2 + flange_height + 50, z=0,
            text=f"Length: {L}mm",
            showarrow=False,
            font=dict(size=12, color='#2C3E50')
        ),
        dict(
            x=0, y=web_center_y + web_height/2 + flange_height + 80, z=depth/2,
            text=f"Height: {H}mm",
            showarrow=False,
            font=dict(size=12, color='#2C3E50')
        )
    ]
    
    fig.update_layout(
        title=dict(
            text="<b>🧱 Cellular I-Beam – True 3D Mesh</b>",
            x=0.5,
            y=0.95,
            xanchor='center',
            yanchor='top',
            font=dict(size=20, color='#2C3E50', family="Arial Black")
        ),
        scene=dict(
            xaxis=dict(
                title='<b>Length (mm)</b>',
                showgrid=True,
                gridcolor='lightgray',
                backgroundcolor='#FAFAFA'
            ),
            yaxis=dict(
                title='<b>Height (mm)</b>',
                showgrid=True,
                gridcolor='lightgray',
                backgroundcolor='#FAFAFA'
            ),
            zaxis=dict(
                title='<b>Depth (mm)</b>',
                showgrid=True,
                gridcolor='lightgray',
                backgroundcolor='#FAFAFA'
            ),
            aspectmode='data',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2),
                center=dict(x=0, y=0, z=0)
            ),
            bgcolor='#F8F9FA'
        ),
        height=600,
        margin=dict(l=0, r=0, t=60, b=0),
        paper_bgcolor='#F8F9FA'
    )
    
    st.plotly_chart(fig, use_container_width=True, config={
        'displayModeBar': True,
        'displaylogo': False,
        'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d']
    })

# Rest of the helper functions remain the same...

def run_analysis(design_parameters, user_query):
    """Run AI analysis for elastic and inelastic load predictions, then calculate performance metrics"""
    
    if not st.session_state.system:
        st.error("System not initialized")
        return
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        status_text.text("🔧 Initializing AI analysis...")
        progress_bar.progress(10)
        
        status_text.text("🧠 Running elastic and inelastic load predictions...")
        progress_bar.progress(30)
        
        status_text.text("📊 Calculating performance metrics...")
        progress_bar.progress(50)
        
        status_text.text("🤖 Generating AI insights...")
        progress_bar.progress(70)
        
        # Run AI analysis for elastic and inelastic load predictions
        if hasattr(st.session_state.system, 'analyze_beam_design'):
            try:
                # Try to run it synchronously first
                ai_results = st.session_state.system.analyze_beam_design(design_parameters, user_query)
                
                # If it returns a coroutine, we need to handle it differently
                if hasattr(ai_results, '__await__'):
                    # Create new event loop for async operation
                    import asyncio
                    try:
                        loop = asyncio.get_event_loop()
                        if loop.is_running():
                            # If loop is running, we can't use asyncio.run()
                            st.error("❌ Cannot run async operations in this context. Please check your system configuration.")
                            return
                        else:
                            ai_results = asyncio.run(ai_results)
                    except RuntimeError:
                        # Create new event loop
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        try:
                            ai_results = loop.run_until_complete(
                                st.session_state.system.analyze_beam_design(design_parameters, user_query)
                            )
                        finally:
                            loop.close()
                            
            except Exception as e:
                st.error(f"❌ AI analysis method error: {str(e)}")
                ai_results = {"status": "workflow_failed", "error": str(e)}
        else:
            st.error("❌ analyze_beam_design method not found in system")
            return
        
        # Extract elastic and inelastic load predictions
        elastic_load = 0
        inelastic_load = 0
        
        # Extract elastic and inelastic load predictions
        if ai_results and "prediction_results" in ai_results:
            prediction_results = ai_results["prediction_results"]
            
            if "predictions" in prediction_results:
                predictions = prediction_results["predictions"]
                
                # Extract elastic and inelastic loads (remove buckling)
                if "elastic_load" in predictions:
                    elastic_load = predictions["elastic_load"].get("value", 0)
                if "inelastic_load" in predictions:
                    inelastic_load = predictions["inelastic_load"].get("value", 0)
        
        # If no predictions found, try alternative structure
        if elastic_load == 0 and inelastic_load == 0:
            if ai_results and "predictions" in ai_results:
                predictions = ai_results["predictions"]
                if "elastic_load" in predictions:
                    elastic_load = predictions["elastic_load"].get("value", 0)
                if "inelastic_load" in predictions:
                    inelastic_load = predictions["inelastic_load"].get("value", 0)
        
        # Use the higher of elastic or inelastic load as the main load capacity
        load_capacity = max(elastic_load, inelastic_load)
        
        # Calculate performance metrics using the standalone calculation function
        # But replace the calculated load capacity with the AI-predicted one
        performance_metrics = calculate_design_metrics_fallback(design_parameters)
        
        # Update the load capacity with AI prediction
        if load_capacity > 0:
            performance_metrics["load_capacity"]["value"] = load_capacity
            # Recalculate performance ratios
            weight = performance_metrics["weight"]["value"]
            cost = performance_metrics["cost"]["value"]
            
            if weight > 0:
                performance_metrics["performance"]["value"] = load_capacity / weight
                performance_metrics["strength_to_weight_ratio"]["value"] = load_capacity / weight
            
            if cost > 0:
                performance_metrics["cost_efficiency"]["value"] = load_capacity / cost
        
        # Combine AI results with performance metrics
        combined_results = {
            "status": "workflow_completed",
            "ai_predictions": {
                "elastic_load": elastic_load,
                "inelastic_load": inelastic_load,
                "load_capacity": load_capacity
            },
            "performance_metrics": performance_metrics,
            "design_parameters": design_parameters,
            "gemini_response": ai_results.get("gemini_response", {})
        }
        
        progress_bar.progress(90)
        status_text.text("✅ AI analysis complete!")
        
        st.session_state.analysis_results = combined_results
        
        progress_bar.progress(100)
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()
        
        st.success("✅ AI analysis completed successfully!")
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ Analysis error: {str(e)}")
        st.error(f"Traceback: {traceback.format_exc()}")
        progress_bar.empty()
        status_text.empty()

def run_optimization(initial_design, optimization_config):
    """Run optimization with progress tracking - FIXED VERSION"""
    
    if not st.session_state.system:
        st.error("System not initialized")
        return
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        status_text.text("🎯 Initializing optimization...")
        progress_bar.progress(10)
        
        status_text.text("🧠 Running classical optimization...")
        progress_bar.progress(25)
        
        if optimization_config.get("include_rl", False):
            status_text.text("🤖 Training RL agent...")
            progress_bar.progress(50)
        else:
            progress_bar.progress(60)
        
        if optimization_config.get("generate_images", False):
            status_text.text("🎨 Generating design images...")
            progress_bar.progress(75)
        else:
            progress_bar.progress(80)
        
        # Run actual optimization - WITHOUT asyncio.run()
        if hasattr(st.session_state.system, 'optimize_beam_design'):
            try:
                results = st.session_state.system.optimize_beam_design(initial_design, optimization_config)
                
                # Handle async if needed
                if hasattr(results, '__await__'):
                    import asyncio
                    try:
                        loop = asyncio.get_event_loop()
                        if loop.is_running():
                            st.error("❌ Cannot run async operations in this context. Please check your system configuration.")
                            return
                        else:
                            results = asyncio.run(results)
                    except RuntimeError:
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        try:
                            results = loop.run_until_complete(
                                st.session_state.system.optimize_beam_design(initial_design, optimization_config)
                            )
                        finally:
                            loop.close()
                            
            except Exception as e:
                st.error(f"❌ Optimization method error: {str(e)}")
                results = {"status": "workflow_failed", "error": str(e)}
        else:
            st.error("❌ optimize_beam_design method not found in system")
            return
        
        progress_bar.progress(95)
        status_text.text("✅ Optimization complete!")
        
        st.session_state.optimization_results = results
        
        progress_bar.progress(100)
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()
        
        if results and results.get("status") == "workflow_completed":
            st.success("✅ Optimization completed successfully!")
            st.rerun()
        else:
            error_msg = results.get('error', 'Unknown error') if results else 'No results returned'
            st.error(f"❌ Optimization failed: {error_msg}")
    
    except Exception as e:
        st.error(f"❌ Optimization error: {str(e)}")
        st.error(f"Traceback: {traceback.format_exc()}")
        progress_bar.empty()
        status_text.empty()

def run_training(elastic_path, inelastic_path, model_types):
    """Run training with progress tracking - FIXED VERSION"""
    
    if not st.session_state.system:
        st.error("System not initialized")
        return
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        status_text.text("📊 Loading and preprocessing data...")
        progress_bar.progress(10)
        
        # Load data directly
        try:
            # Construct full paths
            if not elastic_path.startswith('/') and not elastic_path.startswith('C:'):
                elastic_full_path = project_root / elastic_path
            else:
                elastic_full_path = Path(elastic_path)
                
            if not inelastic_path.startswith('/') and not inelastic_path.startswith('C:'):
                inelastic_full_path = project_root / inelastic_path
            else:
                inelastic_full_path = Path(inelastic_path)
            
            # Check if files exist
            if not elastic_full_path.exists():
                st.error(f"Elastic data file not found: {elastic_full_path}")
                return
                
            if not inelastic_full_path.exists():
                st.error(f"Inelastic data file not found: {inelastic_full_path}")
                return
            
            # Load the data
            elastic_data = pd.read_csv(elastic_full_path)
            inelastic_data = pd.read_csv(inelastic_full_path)
            
            progress_bar.progress(30)
            status_text.text("🧠 Preparing training data...")
            
            # Prepare training data dictionary
            training_data = {
                "elastic": elastic_data,
                "inelastic": inelastic_data
            }
            
            progress_bar.progress(50)
            status_text.text("🧠 Training prediction models...")
            
            # Run actual training - WITHOUT asyncio.run()
            if hasattr(st.session_state.system, 'train_models'):
                try:
                    results = st.session_state.system.train_models(training_data, model_types)
                    
                    # Handle async if needed
                    if hasattr(results, '__await__'):
                        import asyncio
                        try:
                            loop = asyncio.get_event_loop()
                            if loop.is_running():
                                st.error("❌ Cannot run async operations in this context. Please check your system configuration.")
                                return
                            else:
                                results = asyncio.run(results)
                        except RuntimeError:
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                            try:
                                results = loop.run_until_complete(
                                    st.session_state.system.train_models(training_data, model_types)
                                )
                            finally:
                                loop.close()
                                
                except Exception as e:
                    st.error(f"❌ Training method error: {str(e)}")
                    results = {"status": "workflow_failed", "error": str(e)}
            else:
                st.error("❌ train_models method not found in system")
                return
            
            progress_bar.progress(95)
            status_text.text("✅ Training complete!")
            
            progress_bar.progress(100)
            time.sleep(1)
            progress_bar.empty()
            status_text.empty()
            
            if results and results.get("status") == "workflow_completed":
                st.success("✅ Training completed successfully!")
                display_training_results(results)
            elif results and results.get("status") == "workflow_failed":
                error_msg = results.get('error', 'Unknown error')
                st.error(f"❌ Training failed: {error_msg}")
                display_training_results(results)  # Still show any partial results
            else:
                error_msg = results.get('error', 'Unknown error') if results else 'No results returned'
                st.error(f"❌ Training failed: {error_msg}")
                if results:
                    display_training_results(results)  # Show partial results if available
                
        except FileNotFoundError as e:
            st.error(f"Data file not found: {str(e)}")
            return
        except pd.errors.EmptyDataError:
            st.error("One of the data files is empty")
            return
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return
    
    except Exception as e:
        st.error(f"❌ Training error: {str(e)}")
        st.error(f"Traceback: {traceback.format_exc()}")
        progress_bar.empty()
        status_text.empty()

def display_training_results(results):
    """Display training results"""
    
    st.subheader("📊 Training Summary")
    
    # Check for training results in the new structure
    if "prediction_results" in results:
        training_results = results["prediction_results"]
        
        # Display metrics for each model
        for model_name, model_info in training_results.items():
            if isinstance(model_info, dict) and "metrics" in model_info:
                st.write(f"**{model_name.replace('_', ' ').title()}**")
                metrics = model_info["metrics"]
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("R² Score", f"{metrics.get('r2', 0):.3f}")
                with col2:
                    st.metric("RMSE", f"{metrics.get('rmse', 0):.2f}")
                with col3:
                    st.metric("MAE", f"{metrics.get('mae', 0):.2f}")
                with col4:
                    st.metric("Training Samples", f"{metrics.get('training_samples', 0)}")
                
                st.write("---")
        
        # Show saved model paths
        st.info("✅ Models trained and saved to: data/models/")
        
        # Show evaluation results if available
        if "evaluation_results" in results:
            eval_results = results["evaluation_results"]
            if isinstance(eval_results, dict) and "training_evaluation" in eval_results:
                st.success(f"🎯 Training Evaluation: {eval_results['training_evaluation']}")
    
    # Show completion status
    if results.get("status") == "workflow_completed":
        st.success("✅ Training workflow completed successfully!")
    elif results.get("status") == "workflow_failed":
        st.error(f"❌ Training workflow failed: {results.get('error', 'Unknown error')}")
    
    # Show any errors
    if "errors" in results and results["errors"]:
        st.error("⚠️ Errors encountered during training:")
        for error in results["errors"]:
            st.error(f"  - {error}")

def display_analysis_results(results):
    """Display AI analysis results with performance metrics"""
    if not results:
        return

    # Display AI Load Predictions
    if "ai_predictions" in results:
        ai_predictions = results["ai_predictions"]
        st.subheader("🤖 AI Load Predictions")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Elastic Load", f"{ai_predictions.get('elastic_load', 0):.2f} kN")
        with col2:
            st.metric("Inelastic Load", f"{ai_predictions.get('inelastic_load', 0):.2f} kN")
        
        # Show which load was used for capacity
        load_capacity = ai_predictions.get('load_capacity', 0)
        if load_capacity > 0:
            st.info(f"📊 **Load Capacity Used:** {load_capacity:.2f} kN (higher of elastic/inelastic)")

    # Display Performance Metrics in the same format as standalone analysis
    if "performance_metrics" in results:
        metrics = results["performance_metrics"]
        
        st.markdown("""
        <div class="main-header">
            <h1>🏗️ Design Performance Metrics (Fallback)</h1>
        </div>
        """, unsafe_allow_html=True)
        
        # Display metrics in 3-column layout
        col1, col2, col3 = st.columns(3)
        
        with col1:
            load_cap = metrics.get('load_capacity', {})
            weight_val = metrics.get('weight', {})
            
            if isinstance(load_cap, dict):
                st.metric("🚀 Load Capacity", f"{load_cap.get('value', 0):.2f} {load_cap.get('unit', 'kN')}")
            else:
                st.metric("🚀 Load Capacity", f"{load_cap:.2f} kN")
            
            if isinstance(weight_val, dict):
                st.metric("⚖️ Weight", f"{weight_val.get('value', 0):.2f} {weight_val.get('unit', 'kg/m')}")
            else:
                st.metric("⚖️ Weight", f"{weight_val:.2f} kg/m")
                
        with col2:
            cost_val = metrics.get('cost', {})
            perf_val = metrics.get('performance', {})
            
            if isinstance(cost_val, dict):
                st.metric("💰 Cost", f"${cost_val.get('value', 0):.2f} {cost_val.get('unit', '/m')}")
            else:
                st.metric("💰 Cost", f"${cost_val:.2f}/m")
                
            if isinstance(perf_val, dict):
                st.metric("📈 Performance", f"{perf_val.get('value', 0):.3f} {perf_val.get('unit', 'kN/kg')}")
            else:
                st.metric("📈 Performance", f"{perf_val:.3f}")
                
        with col3:
            sw_ratio = metrics.get('strength_to_weight_ratio', {})
            cost_eff = metrics.get('cost_efficiency', {})
            
            if isinstance(sw_ratio, dict):
                st.metric("💪 Strength/Weight", f"{sw_ratio.get('value', 0):.3f} {sw_ratio.get('unit', 'kN/kg')}")
            else:
                st.metric("💪 Strength/Weight", f"{sw_ratio:.3f}")
                
            if isinstance(cost_eff, dict):
                st.metric("🎯 Cost Efficiency", f"{cost_eff.get('value', 0):.3f} {cost_eff.get('unit', 'kN/$')}")
            else:
                st.metric("🎯 Cost Efficiency", f"{cost_eff:.3f}")

    # Display design parameters used
    if "design_parameters" in results:
        st.markdown("---")
        st.subheader("📐 Design Parameters Used")
        params = results["design_parameters"]
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Length (L):** {params['L']} mm")
            st.write(f"**Height (H):** {params['H']} mm")
            st.write(f"**Opening Diameter (Do):** {params['Do']} mm")
            st.write(f"**Web Post Width (WP):** {params['WP']} mm")
        
        with col2:
            st.write(f"**Flange Width (FW):** {params['FW']} mm")
            st.write(f"**Opening Distance (led):** {params['led']} mm")
            st.write(f"**Flange Thickness (TF):** {params['TF']} mm")
            st.write(f"**Web Thickness (TW):** {params['TW']} mm")

    # Display calculation details
    st.markdown("---")
    st.subheader("🧮 Calculation Details")
    st.info("""
    **Calculation Engine:**
    - **Load Capacity:** AI-predicted elastic/inelastic load (higher value used)
    - **Weight:** Steel density × cross-sectional area (minus openings)
    - **Cost:** Material cost + fabrication complexity factors
    - **Performance:** Load capacity / Weight ratio
    - **Strength/Weight:** Load capacity / Weight ratio
    - **Cost Efficiency:** Load capacity / Cost ratio
    """)

    # Gemini insights
    if "gemini_response" in results:
        gemini_data = results["gemini_response"]

        # --- تقرير شامل ---
        if "comprehensive_report" in gemini_data and gemini_data["comprehensive_report"]:
            st.markdown("---")
            st.subheader("🧠 AI Analysis Report")
            with st.expander("View Full Report", expanded=True):
                st.markdown(gemini_data["comprehensive_report"], unsafe_allow_html=True)

        # --- سؤال المستخدم وإجابة Gemini ---
        if "query_response" in gemini_data and gemini_data["query_response"]:
            st.subheader("❓ User Question & Gemini Answer")
            user_q = results.get("user_query", "")
            if user_q:
                st.markdown(f"**User:** {user_q}")
            st.markdown(f"**Gemini:** {gemini_data['query_response']}")

        # --- التوصيات ---
        if "recommendations" in gemini_data and gemini_data["recommendations"]:
            st.subheader("💡 AI Recommendations")
            for i, rec in enumerate(gemini_data["recommendations"], 1):
                st.markdown(f"**{i}.** {rec}")

        # --- ملخصات الذاكرة ---
        if "memory_insights" in gemini_data and gemini_data["memory_insights"]:
            with st.expander("🧠 Memory Insights", expanded=False):
                for insight in gemini_data["memory_insights"]:
                    st.info(insight)

        # --- معالجة الأخطاء ---
        if "error" in gemini_data and gemini_data["error"]:
            st.error(f"Gemini Error: {gemini_data['error']}")

def display_optimization_results(results):
    """Display optimization results"""
    
    if not results:
        return
    
    st.subheader("🎯 Optimization Results")
    
    # Synthesis results
    if "synthesis_results" in results and "best_solution" in results["synthesis_results"]:
        best_solution = results["synthesis_results"]["best_solution"]
        
        if "parameters" in best_solution:
            st.subheader("📐 Optimized Parameters")
            
            params_df = pd.DataFrame([
                {"Parameter": k, "Value": f"{v:.2f}", "Unit": "mm"} 
                for k, v in best_solution["parameters"].items()
            ])
            
            st.dataframe(params_df, use_container_width=True)
    
    # Design images
    if "design_optimization_results" in results:
        design_opt = results["design_optimization_results"]
        if "design_images" in design_opt and design_opt["design_images"]:
            st.subheader("🎨 Generated Design Images")
            
            images = design_opt["design_images"]
            cols = st.columns(min(len(images), 3))
            
            for i, image_path in enumerate(images):
                if os.path.exists(image_path):
                    with cols[i % 3]:
                        st.image(image_path, caption=f"Design View {i+1}")

def create_prediction_chart(predictions):
    """Create prediction visualization chart"""
    
    if not predictions:
        return
    
    # Extract prediction values
    load_types = []
    values = []
    lower_bounds = []
    upper_bounds = []
    
    for load_type, pred_data in predictions.items():
        if isinstance(pred_data, dict) and "value" in pred_data:
            load_types.append(load_type.replace('_', ' ').title())
            values.append(pred_data['value'])
            
            if "confidence_interval" in pred_data:
                ci = pred_data["confidence_interval"]
                lower_bounds.append(ci[0])
                upper_bounds.append(ci[1])
            else:
                lower_bounds.append(pred_data['value'] * 0.9)
                upper_bounds.append(pred_data['value'] * 1.1)
    
    if not values:
        return
    
    # Create chart
    fig = go.Figure()
    
    # Add bars
    fig.add_trace(go.Bar(
        x=load_types,
        y=values,
        name="Predicted Load",
        marker_color="lightblue",
        error_y=dict(
            type='data',
            symmetric=False,
            array=[ub - val for ub, val in zip(upper_bounds, values)],
            arrayminus=[val - lb for lb, val in zip(lower_bounds, values)],
            visible=True
        )
    ))
    
    fig.update_layout(
        title="Load Predictions with Confidence Intervals",
        xaxis_title="Load Type",
        yaxis_title="Load (kN)",
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)

def save_uploaded_file(uploaded_file, filename):
    """Save uploaded file to data directory"""
    
    os.makedirs("data/uploaded", exist_ok=True)
    file_path = f"data/uploaded/{filename}"
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path

if __name__ == "__main__":
    main()