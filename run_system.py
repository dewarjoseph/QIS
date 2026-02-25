import sys
import os
import pathlib

def setup_environment():
    """
    Configures sys.path to ensure the QIS package is importable.
    """
    # Get the directory containing this script (C:\...\QIS)
    current_dir = pathlib.Path(__file__).parent.absolute()
    
    # Get the parent directory (C:\...\repos)
    parent_dir = current_dir.parent
    
    print(f"Adding {parent_dir} to PYTHONPATH")
    sys.path.insert(0, str(parent_dir))

def main():
    setup_environment()
    
    try:
        print("\n--- MEASURING CONTINUOUS ENERGETIC TOPOLOGY ---")
        from QIS.benchmarks import benchmark_classifiers
        from QIS.benchmarks import tuning
        
        print("\n[1/2] Running Classifier Benchmarks...")
        benchmark_classifiers.run_benchmarks()
        
        print("\n[2/2] Running Hyperparameter Physic Tuning...")
        tuning.run_tuning()
        
        print("\n>>> System Execution Complete. Check artifacts for results.")
        
    except ImportError as e:
        print(f"\nCRITICAL IMPORT ERROR: {e}")
        print("Ensure you are running this script from within the 'QIS' directory.")
        print(f"Current sys.path: {sys.path}")

if __name__ == "__main__":
    main()
