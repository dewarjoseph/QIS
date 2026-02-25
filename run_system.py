import sys
import os
import pathlib
import time

def setup_environment():
    """
    Configures sys.path to ensure the QIS package is importable.
    """
    current_dir = pathlib.Path(__file__).parent.absolute()
    parent_dir = current_dir.parent
    
    print(f"Adding {parent_dir} to PYTHONPATH")
    sys.path.insert(0, str(parent_dir))

def main():
    setup_environment()
    
    try:
        print("\n" + "="*60)
        print("  ENERGETIC TOPOLOGY v2 — Vectorized Engine")
        print("="*60)
        
        from QIS.benchmarks import benchmark_classifiers
        from QIS.benchmarks import tuning
        
        print("\n[1/2] Running Classifier Benchmarks...")
        t0 = time.time()
        results = benchmark_classifiers.run_benchmarks()
        t1 = time.time()
        
        print(f"\n--- Benchmark Results (total: {t1-t0:.1f}s) ---")
        for name, r in results.items():
            print(f"  {name:30s} | Acc: {r['acc']:.3f} | Time: {r['time']:.2f}s")
        
        benchmark_classifiers.plot_metrics(results)
        
        print("\n[2/2] Running Hyperparameter Physics Tuning...")
        tuning.run_tuning()
        
        print("\n>>> System Execution Complete. Check artifacts for results.")
        
    except ImportError as e:
        print(f"\nCRITICAL IMPORT ERROR: {e}")
        print("Ensure you are running this script from within the 'QIS' directory.")
        print(f"Current sys.path: {sys.path}")

if __name__ == "__main__":
    main()
