"""
Anomaly Detection Testing Script

Loads pre-trained model and evaluates on test dataset.
Generates anomaly scores, predictions, and visualizations.
"""

import os
import sys
import logging
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader
from typing import Tuple, List

from datasets.dataset import VideoDataset
from models.hybrid_model import HybridModel
from evaluate.anomaly_score import compute_anomaly_score

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def validate_paths(test_path: str, model_path: str) -> bool:
    """
    Validate required paths exist and are accessible.
    
    Args:
        test_path: Path to test data directory
        model_path: Path to model checkpoint
        
    Returns:
        True if all paths valid, False otherwise
    """
    if not os.path.exists(test_path):
        logger.error(f"Test path not found: {test_path}")
        return False
    
    if len(os.listdir(test_path)) == 0:
        logger.error(f"Test folder is empty: {test_path}")
        return False
    
    if not os.path.exists(model_path):
        logger.error(f"Model checkpoint not found: {model_path}")
        return False
    
    return True


def load_model(model_path: str, device: torch.device) -> HybridModel:
    """
    Load model from checkpoint with safe parameter loading.
    
    Args:
        model_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded model in eval mode
    """
    try:
        logger.info(f"Loading model from {model_path}...")
        model = HybridModel().to(device)
        
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        
        # Safe loading: skip FC layers due to architecture compatibility
        state_dict = {k: v for k, v in state_dict.items() if "fc" not in k}
        
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        
        logger.info("✅ Model loaded successfully")
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        sys.exit(1)


def run_inference(model: HybridModel, test_loader: DataLoader, 
                 device: torch.device) -> np.ndarray:
    """
    Run model inference on test dataset.
    
    Args:
        model: Trained model
        test_loader: DataLoader for test data
        device: Device to run inference on
        
    Returns:
        Array of anomaly scores
    """
    scores = []
    
    logger.info("Starting inference...")
    
    try:
        with torch.no_grad():
            for idx, (inputs, target) in enumerate(test_loader):
                inputs, target = inputs.to(device), target.to(device)
                
                pred = model(inputs)
                score = compute_anomaly_score(pred, target)
                scores.append(score)
                
                if (idx + 1) % 10 == 0:
                    logger.info(f"Processed {idx + 1} batches | Latest score: {score:.6f}")
        
        logger.info(f"✅ Inference complete. Total samples: {len(scores)}")
        return np.array(scores)
        
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        sys.exit(1)


def post_process_scores(scores: np.ndarray, smoothing_window: int = 5) -> np.ndarray:
    """
    Post-process anomaly scores with smoothing.
    
    Args:
        scores: Raw anomaly scores
        smoothing_window: Window size for smoothing
        
    Returns:
        Smoothed scores
    """
    smoothed = np.convolve(scores, np.ones(smoothing_window)/smoothing_window, mode='same')
    logger.info(f"Applied smoothing with window size {smoothing_window}")
    return smoothed


def main():
    """Main testing pipeline."""
    print("[*] Starting Anomaly Detection...\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Paths
    test_path = "data/processed/test"
    model_path = "outputs/checkpoints/model_epoch_5.pth"
    
    # Validate paths
    if not validate_paths(test_path, model_path):
        sys.exit(1)

    # Load model
    model = load_model(model_path, device)

    # Load dataset
    try:
        test_dataset = VideoDataset(test_path, sequence_length=10)
        logger.info(f"Loaded test dataset: {len(test_dataset)} samples")
        
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
        
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        sys.exit(1)

    # Run inference
    scores = run_inference(model, test_loader, device)
    
    # Post-process scores
    scores_smooth = post_process_scores(scores)

    # Calculate threshold (95th percentile)
    threshold = np.percentile(scores_smooth, 95)
    logger.info(f"Anomaly threshold: {threshold:.6f}")

    # Generate predictions
    predictions = (scores_smooth > threshold).astype(int)
    anomaly_count = np.sum(predictions)

    logger.info(f"Detected {anomaly_count} anomalies out of {len(scores)} frames")
    
    # Save results
    try:
        Path("outputs").mkdir(exist_ok=True)
        
        np.save("outputs/anomaly_scores.npy", scores_smooth)
        np.save("outputs/anomaly_labels.npy", predictions)
        np.save("outputs/anomaly_frame_indices.npy", np.where(predictions > 0)[0])
        
        logger.info("✅ Results saved to outputs/")
        
    except Exception as e:
        logger.error(f"Failed to save results: {e}")

    # Visualize results
    try:
        plt.figure(figsize=(14, 6))
        plt.plot(scores_smooth, label="Anomaly Score", linewidth=2)
        plt.axhline(y=threshold, color='r', linestyle='--', label=f"Threshold: {threshold:.4f}", linewidth=2)
        plt.scatter(np.where(predictions > 0)[0], scores_smooth[predictions > 0], 
                   color='red', s=100, label="Detected Anomalies", zorder=5)
        plt.xlabel("Frame Index", fontsize=12)
        plt.ylabel("Anomaly Score", fontsize=12)
        plt.title("Anomaly Detection Results", fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("outputs/anomaly_plot.png", dpi=300)
        logger.info("✅ Visualization saved to outputs/anomaly_plot.png")
        plt.close()
        
    except Exception as e:
        logger.error(f"Failed to create visualization: {e}")
    
    # Print summary
    print("="*60)
    print("[RESULTS] TESTING COMPLETE")
    print("="*60)
    print(f"Total Frames: {len(scores)}")
    print(f"Anomalies Detected: {anomaly_count}")
    print(f"Detection Rate: {(anomaly_count/len(scores)*100):.2f}%")
    print(f"Score Range: [{scores_smooth.min():.6f}, {scores_smooth.max():.6f}]")
    print(f"Mean Score: {scores_smooth.mean():.6f}")
    print("="*60 + "\n")
    logger.info("[SUCCESS] Testing pipeline complete!")


if __name__ == "__main__":
    main()