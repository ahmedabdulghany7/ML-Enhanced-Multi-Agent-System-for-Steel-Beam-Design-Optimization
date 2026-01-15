import streamlit as st
import math
from typing import Dict, Any

# Page configuration
st.set_page_config(
    page_title="Structural Design Analysis",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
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
</style>
""", unsafe_allow_html=True)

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

def display_analysis_results(metrics: Dict[str, Any]):
    """Display analysis results in the same format as the original project"""
    
    st.markdown("""
    <div class="main-header">
        <h1>📊 Analysis Results</h1>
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
    """Main application entry point"""
    
    # Initialize session state
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = None
    if 'design_parameters' not in st.session_state:
        st.session_state.design_parameters = None
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏗️ Structural Design Analysis</h1>
        <p>Standalone application for cellular beam performance analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for parameter input
    with st.sidebar:
        st.header("🎛️ Design Parameters")
        
        # Default parameters (same as original project)
        L = st.number_input("Length (L) [mm]", min_value=3000, max_value=12000, value=4000, step=100)
        H = st.number_input("Height (H) [mm]", min_value=400, max_value=1200, value=700, step=50)
        Do = st.number_input("Opening Diameter (Do) [mm]", min_value=200, max_value=800, value=560, step=20)
        WP = st.number_input("Web Post Width (WP) [mm]", min_value=40, max_value=200, value=56, step=5)
        FW = st.number_input("Flange Width (FW) [mm]", min_value=100, max_value=300, value=162, step=10)
        led = st.number_input("Opening Distance (led) [mm]", min_value=200, max_value=600, value=488, step=20)
        TF = st.number_input("Flange Thickness (TF) [mm]", min_value=10, max_value=40, value=15, step=1)
        TW = st.number_input("Web Thickness (TW) [mm]", min_value=6, max_value=20, value=9, step=1)
        
        st.markdown("---")
        
        # Calculate button
        if st.button("🚀 Calculate Metrics", type="primary", use_container_width=True):
            try:
                # Create design parameters dictionary
                design_parameters = {
                    "L": L, "H": H, "Do": Do, "WP": WP,
                    "FW": FW, "led": led, "TF": TF, "TW": TW
                }
                
                # Calculate metrics using the exact same function
                metrics = calculate_design_metrics_fallback(design_parameters)
                
                # Store results in session state
                st.session_state.analysis_results = metrics
                st.session_state.design_parameters = design_parameters
                
                st.success("✅ Analysis completed successfully!")
                
                # Force rerun to display results
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Analysis failed: {str(e)}")
    
    # Main content area - Always show analysis results if available
    if st.session_state.analysis_results is not None:
        # Display the analysis results
        display_analysis_results(st.session_state.analysis_results)
        
        # Display design parameters used
        if st.session_state.design_parameters is not None:
            st.markdown("---")
            st.subheader("📐 Design Parameters Used")
            params = st.session_state.design_parameters
            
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
        - **Load Capacity:** Based on beam theory with opening effects
        - **Weight:** Steel density × cross-sectional area (minus openings)
        - **Cost:** Material cost + fabrication complexity factors
        - **Performance:** Load capacity / Weight ratio
        - **Strength/Weight:** Load capacity / Weight ratio
        - **Cost Efficiency:** Load capacity / Cost ratio
        """)
        
        # Error handling display
        if 'error' in st.session_state.analysis_results:
            st.error(f"⚠️ Calculation Error: {st.session_state.analysis_results['error']}")
    
    else:
        # Initial state - show instructions and default preview
        st.info("""
        **📋 Instructions:**
        1. Use the sidebar to adjust design parameters
        2. Click "Calculate Metrics" to perform analysis
        3. View the results in the main area
        
        **🎯 Features:**
        - Real-time calculation of 6 key performance metrics
        - Same calculation engine as the original project
        - Clean, modern interface
        - Proper error handling and fallback values
        """)
        
        # Show default metrics preview
        st.subheader("📊 Default Design Preview")
        default_params = {
            'L': 4000, 'H': 700, 'Do': 560, 'WP': 56,
            'FW': 162, 'led': 488, 'TF': 15, 'TW': 9
        }
        default_metrics = calculate_design_metrics_fallback(default_params)
        display_analysis_results(default_metrics)

if __name__ == "__main__":
    main() 