"""
Presentation Mode - Clean Output for Reviews/Panels

Runs the complete workflow with professional, minimal output
suitable for review panels and stakeholders.
"""

import subprocess
import sys
import os
from pathlib import Path
import time


def print_header(text):
    """Print a formatted header."""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)


def print_section(text):
    """Print a formatted section."""
    print(f"\n>> {text}")
    print("-" * 70)


def main():
    """Run pipeline - numerical scoring only."""
    
    # Run inference silently
    subprocess.run(["python", "test.py"], capture_output=True)
    
    # Run visualization silently
    subprocess.run(["python", "results_visualization.py"], capture_output=True)
    
    # Load and display only numerical scores
    try:
        import numpy as np
        
        scores = np.load('outputs/anomaly_scores.npy')
        labels = np.load('outputs/anomaly_labels.npy')
        
        print("\n=== NUMERICAL SCORING RESULTS ===\n")
        print(f"Detection Rate: {(labels.sum() / len(labels) * 100):.2f}%")
        print(f"Total Frames: {len(scores)}")
        print(f"Anomalies Detected: {int(labels.sum())}")
        print(f"Mean Score: {scores.mean():.6f}")
        print(f"Min Score: {scores.min():.6f}")
        print(f"Max Score: {scores.max():.6f}")
        print(f"Std Dev: {scores.std():.6f}")
        print(f"Threshold: {scores.mean() + scores.std():.6f}")
        
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
