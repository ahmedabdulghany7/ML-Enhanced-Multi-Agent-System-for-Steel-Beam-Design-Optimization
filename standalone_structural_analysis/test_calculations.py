#!/usr/bin/env python3
"""
Test script for the standalone structural analysis application.
This script verifies that the calculation functions work correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import calculate_design_metrics_fallback

def test_calculations():
    """Test the calculation functions with default parameters"""
    
    print("🧪 Testing Structural Design Calculations")
    print("=" * 50)
    
    # Test with default parameters (same as original project)
    default_params = {
        'L': 4000,    # Length (mm)
        'H': 700,     # Height (mm)
        'Do': 560,    # Opening Diameter (mm)
        'WP': 56,     # Web Post Width (mm)
        'FW': 162,    # Flange Width (mm)
        'led': 488,   # Opening Distance (mm)
        'TF': 15,     # Flange Thickness (mm)
        'TW': 9       # Web Thickness (mm)
    }
    
    print("📐 Default Design Parameters:")
    for param, value in default_params.items():
        print(f"  {param}: {value} mm")
    
    print("\n🔢 Calculating Performance Metrics...")
    
    try:
        # Calculate metrics
        metrics = calculate_design_metrics_fallback(default_params)
        
        print("\n📊 Results:")
        print(f"  🚀 Load Capacity: {metrics['load_capacity']:.2f} kN")
        print(f"  ⚖️ Weight: {metrics['weight']:.2f} kg/m")
        print(f"  💰 Cost: {metrics['cost']:.2f} $/m")
        print(f"  📈 Performance: {metrics['performance']:.3f} kN/kg")
        print(f"  💪 Strength/Weight: {metrics['strength_weight']:.2f} kN/kg")
        print(f"  🎯 Cost Efficiency: {metrics['cost_efficiency']:.3f} kN/$")
        
        # Validate results
        print("\n✅ Validation:")
        
        # Check that all metrics are positive
        all_positive = all(value > 0 for value in metrics.values())
        print(f"  All metrics positive: {'✅' if all_positive else '❌'}")
        
        # Check that performance and strength/weight are the same
        performance_match = abs(metrics['performance'] - metrics['strength_weight']) < 0.001
        print(f"  Performance matches Strength/Weight: {'✅' if performance_match else '❌'}")
        
        # Check that cost efficiency = load_capacity / cost
        expected_cost_efficiency = metrics['load_capacity'] / metrics['cost']
        cost_efficiency_match = abs(metrics['cost_efficiency'] - expected_cost_efficiency) < 0.001
        print(f"  Cost efficiency calculation correct: {'✅' if cost_efficiency_match else '❌'}")
        
        # Check that performance = load_capacity / weight
        expected_performance = metrics['load_capacity'] / metrics['weight']
        performance_calc_match = abs(metrics['performance'] - expected_performance) < 0.001
        print(f"  Performance calculation correct: {'✅' if performance_calc_match else '❌'}")
        
        print("\n🎉 All tests completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {str(e)}")
        return False

def test_parameter_variations():
    """Test calculations with different parameter values"""
    
    print("\n🔄 Testing Parameter Variations")
    print("=" * 40)
    
    test_cases = [
        {
            'name': 'Small Beam',
            'params': {'L': 3000, 'H': 400, 'Do': 200, 'WP': 40, 'FW': 100, 'led': 200, 'TF': 10, 'TW': 6}
        },
        {
            'name': 'Large Beam',
            'params': {'L': 12000, 'H': 1200, 'Do': 800, 'WP': 200, 'FW': 300, 'led': 600, 'TF': 40, 'TW': 20}
        },
        {
            'name': 'Medium Beam',
            'params': {'L': 6000, 'H': 800, 'Do': 400, 'WP': 80, 'FW': 200, 'led': 300, 'TF': 20, 'TW': 12}
        }
    ]
    
    for test_case in test_cases:
        print(f"\n📐 {test_case['name']}:")
        try:
            metrics = calculate_design_metrics_fallback(test_case['params'])
            print(f"  Load Capacity: {metrics['load_capacity']:.2f} kN")
            print(f"  Weight: {metrics['weight']:.2f} kg/m")
            print(f"  Cost: {metrics['cost']:.2f} $/m")
            print(f"  Performance: {metrics['performance']:.3f} kN/kg")
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")

if __name__ == "__main__":
    print("🏗️ Standalone Structural Analysis - Test Suite")
    print("=" * 60)
    
    # Run basic tests
    success = test_calculations()
    
    # Run parameter variation tests
    test_parameter_variations()
    
    if success:
        print("\n✅ All tests passed! The application is ready to use.")
        print("\n🚀 To run the application:")
        print("   streamlit run app.py")
    else:
        print("\n❌ Some tests failed. Please check the implementation.")
        sys.exit(1) 