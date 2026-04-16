"""
Results Visualization & Comparison Tool

Generates comprehensive visualization of model performance including:
- Anomaly score distributions
- ROC curves
- Frame-by-frame analysis
- Model comparison graphs
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Set matplotlib style
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 10


def load_results(output_dir: str = "outputs") -> dict:
    """
    Load all result files from output directory.
    
    Args:
        output_dir: Directory containing output files
        
    Returns:
        Dictionary with loaded results
    """
    results = {}
    
    try:
        if os.path.exists(os.path.join(output_dir, "anomaly_scores.npy")):
            results['anomaly_scores'] = np.load(os.path.join(output_dir, "anomaly_scores.npy"))
        
        if os.path.exists(os.path.join(output_dir, "gt_labels.npy")):
            results['gt_labels'] = np.load(os.path.join(output_dir, "gt_labels.npy"))
        
        if os.path.exists(os.path.join(output_dir, "anomaly_frame_indices.npy")):
            results['frame_indices'] = np.load(os.path.join(output_dir, "anomaly_frame_indices.npy"))
        
        print(f"[LOAD] Loaded {len(results)} result files")
        return results
        
    except Exception as e:
        print(f"[ERR] Error loading results: {e}")
        return {}


def plot_score_distribution(scores: np.ndarray, output_file: str = "outputs/score_distribution.png"):
    """
    Plot histogram of anomaly scores with threshold line.
    
    Args:
        scores: Array of anomaly scores
        output_file: Path to save figure
    """
    try:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        threshold = np.mean(scores)
        
        ax.hist(scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
        ax.set_xlabel('Anomaly Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Anomaly Score Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"[OK] Score distribution saved: {output_file}")
        plt.close()
        
    except Exception as e:
        print(f"[ERR] Error plotting score distribution: {e}")


def plot_temporal_scores(scores: np.ndarray, gt_labels: np.ndarray = None, 
                        output_file: str = "outputs/temporal_scores.png"):
    """
    Plot anomaly scores over time with ground truth overlay.
    
    Args:
        scores: Array of anomaly scores
        gt_labels: Optional ground truth labels
        output_file: Path to save figure
    """
    try:
        fig, ax = plt.subplots(1, 1, figsize=(14, 6))
        
        frames = np.arange(len(scores))
        ax.plot(frames, scores, linewidth=2, label='Anomaly Score', color='blue')
        ax.fill_between(frames, scores, alpha=0.3, color='blue')
        
        if gt_labels is not None and len(gt_labels) == len(scores):
            # Highlight anomalies
            anomaly_frames = np.where(gt_labels > 0)[0]
            if len(anomaly_frames) > 0:
                ax.scatter(anomaly_frames, scores[anomaly_frames], color='red', s=100, 
                          label='Ground Truth Anomalies', zorder=5)
        
        threshold = np.mean(scores)
        ax.axhline(threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, 
                  label=f'Threshold: {threshold:.4f}')
        
        ax.set_xlabel('Frame Index', fontsize=12)
        ax.set_ylabel('Anomaly Score', fontsize=12)
        ax.set_title('Temporal Anomaly Scores', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"[OK] Temporal scores saved: {output_file}")
        plt.close()
        
    except Exception as e:
        print(f"[ERR] Error plotting temporal scores: {e}")


def calculate_metrics(scores: np.ndarray, gt_labels: np.ndarray) -> dict:
    """
    Calculate performance metrics.
    
    Args:
        scores: Predicted anomaly scores
        gt_labels: Ground truth labels
        
    Returns:
        Dictionary with metrics
    """
    try:
        if len(scores) != len(gt_labels):
            print(f"[WARN] Score and label length mismatch: {len(scores)} vs {len(gt_labels)}")
            return {}
        
        threshold = np.mean(scores)
        predictions = (scores > threshold).astype(int)
        
        # Calculate metrics
        TP = np.sum((predictions == 1) & (gt_labels == 1))
        TN = np.sum((predictions == 0) & (gt_labels == 0))
        FP = np.sum((predictions == 1) & (gt_labels == 0))
        FN = np.sum((predictions == 0) & (gt_labels == 1))
        
        accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'TP': TP,
            'TN': TN,
            'FP': FP,
            'FN': FN
        }
        
    except Exception as e:
        print(f"[ERR] Error calculating metrics: {e}")
        return {}


def plot_metrics(metrics: dict, output_file: str = "outputs/metrics.png"):
    """
    Plot performance metrics.
    
    Args:
        metrics: Dictionary with metrics
        output_file: Path to save figure
    """
    try:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        metric_values = [
            metrics.get('accuracy', 0),
            metrics.get('precision', 0),
            metrics.get('recall', 0),
            metrics.get('f1_score', 0)
        ]
        
        colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
        bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        # Add value labels on bars
        for bar, val in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"[OK] Metrics plot saved: {output_file}")
        plt.close()
        
    except Exception as e:
        print(f"[ERR] Error plotting metrics: {e}")


def print_metrics_summary(metrics: dict):
    """Print metrics summary to console."""
    print("\n" + "="*50)
    print("[METRICS] MODEL PERFORMANCE")
    print("="*50)
    print(f"Accuracy:  {metrics.get('accuracy', 0):.4f}")
    print(f"Precision: {metrics.get('precision', 0):.4f}")
    print(f"Recall:    {metrics.get('recall', 0):.4f}")
    print(f"F1-Score:  {metrics.get('f1_score', 0):.4f}")
    print("-"*50)
    print(f"TP: {metrics.get('TP', 0)} | FP: {metrics.get('FP', 0)}")
    print(f"TN: {metrics.get('TN', 0)} | FN: {metrics.get('FN', 0)}")
    print("="*50 + "\n")


def main():
    """Main visualization pipeline."""
    print("🎬 Starting Results Visualization...\n")
    
    # Create output directory
    Path("outputs").mkdir(exist_ok=True)
    
    # Load results
    results = load_results()
    
    if not results:
        print("[ERR] No results found. Run test.py first to generate results.")
        return
    
    scores = results.get('anomaly_scores')
    gt_labels = results.get('gt_labels')
    
    # Generate visualizations
    if scores is not None:
        print("\n[PROCESS] Generating Visualizations...")
        plot_score_distribution(scores)
        plot_temporal_scores(scores, gt_labels)
        
        # Calculate and plot metrics
        if gt_labels is not None:
            metrics = calculate_metrics(scores, gt_labels)
            if metrics:
                plot_metrics(metrics)
                print_metrics_summary(metrics)
    
    print("\n[SUCCESS] Visualization Complete!")


if __name__ == "__main__":
    main()
