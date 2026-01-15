# Standalone Structural Design Analysis

A standalone Python application that displays structural design analysis results for cellular beams using the exact same calculation methods and display format as the original project.

## Features

### Core Features
- **Design Performance Metrics Display** - Shows the same 6 metrics as the original:
  - Load Capacity (kN)
  - Weight (kg/m)
  - Cost ($/m)
  - Performance (kN/kg)
  - Strength/Weight (kN/kg)
  - Cost Efficiency (kN/$)

### Calculation Engine
- **Load capacity calculation** using beam theory and opening effects
- **Weight calculation** using steel density and cross-sectional area
- **Cost calculation** with material and fabrication factors
- **Performance metrics** (strength-to-weight ratio, cost efficiency)

### User Interface
- Clean, modern interface with title "📊 Analysis Results"
- Subtitle "🏗️ Design Performance Metrics (Fallback)"
- Metrics displayed in a 3-column layout
- Proper formatting with units and decimal places

## Technical Requirements

- **Framework**: Streamlit for the web interface
- **Calculations**: Implements the exact same calculation methods from the original project
- **Default Parameters**: Uses the same default beam parameters
- **Error Handling**: Includes proper error handling and fallback values
- **Styling**: Matches the visual style of the original metrics display

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the application:
```bash
streamlit run app.py
```

2. Open your web browser and navigate to the URL shown in the terminal (typically http://localhost:8501)

3. Use the sidebar to input design parameters:
   - Length (L) [mm]
   - Height (H) [mm]
   - Opening Diameter (Do) [mm]
   - Web Post Width (WP) [mm]
   - Flange Width (FW) [mm]
   - Opening Distance (led) [mm]
   - Flange Thickness (TF) [mm]
   - Web Thickness (TW) [mm]

4. Click "🚀 Calculate Metrics" to perform the analysis

5. View the results in the main area:
   - Performance metrics in a 3-column layout
   - Design parameters table
   - Design ratios (opening ratio, slenderness ratio, flange/web ratio)

## Calculation Methods

The application uses the exact same calculation formulas from the original project:

### Load Capacity (kN)
```python
# Moment of inertia with opening effect
I_gross = (fw * h**3) / 12 - ((fw - tw) * (h - 2*tf)**3) / 12
opening_ratio = do / h
I_net = I_gross * (1 - 0.6 * opening_ratio)
elastic_load = (I_net * 235) / (h * 1000)
```

### Weight (kg/m)
```python
# Cross-sectional area
flange_area = 2 * tf * fw
web_area = tw * (h - 2 * tf)
opening_area = π * (do/2)² * 0.7
net_area = flange_area + web_area - opening_area
weight_per_meter = net_area * steel_density
```

### Cost ($/m)
```python
# Cost factors
material_cost_per_kg = 2.5  # USD per kg
fabrication_complexity = 1.3  # 30% increase for cellular beams
opening_ratio = Do / H
complexity_factor = 1 + 0.5 * opening_ratio
total_cost = weight * material_cost_per_kg * fabrication_complexity * complexity_factor
```

### Performance Metrics
- **Performance (kN/kg)**: Load capacity / Weight
- **Strength/Weight (kN/kg)**: Same as Performance
- **Cost Efficiency (kN/$)**: Load capacity / Cost

## File Structure

```
standalone_structural_analysis/
├── app.py              # Main application file
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Key Functions

- `calculate_design_metrics_fallback()` - Exact copy of the calculation logic
- `display_analysis_results()` - Streamlit interface for displaying metrics
- `main()` - Main application entry point

## Display Format

- Uses `st.metric()` for each metric with proper formatting
- 3-column layout using `st.columns(3)`
- Includes emojis and proper titles
- Formats numbers with appropriate decimal places (2 for most, 3 for performance)

## Compatibility

This standalone application produces identical results to the original project's analysis display but runs independently without requiring the full AI system infrastructure. 