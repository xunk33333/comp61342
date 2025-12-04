"""
Regenerate visualization charts (English labels)
"""

import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from hyperparameter_search import analyze_results

def load_results():
    """Load existing experiment results"""
    results_file = 'hyperparameter_search_results/hyperparameter_search_results.json'
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # Filter successful experiments
    successful_results = [r for r in results if r.get('success', False)]
    print(f"Loaded {len(successful_results)} successful experiment results")
    return successful_results

def regenerate_visualizations():
    """Regenerate visualization charts"""
    results = load_results()
    
    # Call analyze_results function to regenerate charts
    # Note: analyze_results will regenerate summary report, but we only need charts
    # So we need to directly call generate_visualizations function
    
    from hyperparameter_search import generate_visualizations
    
    # Regenerate visualization charts
    generate_visualizations(results, 'hyperparameter_search_results')
    
    print("Visualization charts regenerated (English labels)")

if __name__ == "__main__":
    regenerate_visualizations()
