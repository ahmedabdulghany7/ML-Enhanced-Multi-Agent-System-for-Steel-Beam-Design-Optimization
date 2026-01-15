#!/usr/bin/env python3
"""
Launcher script for the standalone structural analysis application.
This script checks dependencies and launches the Streamlit app.
"""

import sys
import subprocess
import importlib.util

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = ['streamlit', 'numpy', 'pandas']
    missing_packages = []
    
    print("🔍 Checking dependencies...")
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} - not installed")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install missing packages with:")
        print("  pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies are available!")
    return True

def run_streamlit_app():
    """Run the Streamlit application"""
    try:
        print("🚀 Starting Streamlit application...")
        print("📱 The app will open in your default web browser")
        print("🔗 URL: http://localhost:8501")
        print("\n💡 Tips:")
        print("  - Use the sidebar to adjust design parameters")
        print("  - Click 'Calculate Metrics' to perform analysis")
        print("  - Press Ctrl+C to stop the application")
        print("\n" + "="*50)
        
        # Run streamlit app
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
        
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"\n❌ Error running application: {str(e)}")
        return False
    
    return True

def main():
    """Main launcher function"""
    print("🏗️ Standalone Structural Analysis")
    print("=" * 40)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Run the application
    run_streamlit_app()

if __name__ == "__main__":
    main() 