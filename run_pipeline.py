"""
Comprehensive Testing & Analysis Pipeline

Runs the complete workflow:
1. Model testing and inference
2. Results visualization
3. Performance reporting
"""

import subprocess
import sys
import os
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_command(cmd: str, description: str) -> bool:
    """
    Run a shell command and log results.
    
    Args:
        cmd: Command to execute
        description: Human-readable description
        
    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info(f"Starting: {description}...")
        result = subprocess.run(cmd, shell=True, capture_output=False, timeout=300)
        
        if result.returncode == 0:
            logger.info(f"✅ {description} completed successfully")
            return True
        else:
            logger.error(f"❌ {description} failed with code {result.returncode}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error(f"❌ {description} timed out")
        return False
    except Exception as e:
        logger.error(f"❌ {description} failed: {e}")
        return False


def main():
    """Run complete pipeline."""
    print("\n" + "="*70)
    print("🚀 HYBRID VIDEO ANOMALY DETECTION - COMPLETE PIPELINE")
    print("="*70 + "\n")
    
    # Create outputs directory
    Path("outputs").mkdir(exist_ok=True)
    
    # Step 1: Run testing
    logger.info("\n" + "-"*70)
    logger.info("STEP 1: Model Testing & Inference")
    logger.info("-"*70)
    
    if not run_command("python test.py", "Model inference"):
        logger.error("Pipeline halted: Testing failed")
        return False
    
    # Step 2: Generate visualizations
    logger.info("\n" + "-"*70)
    logger.info("STEP 2: Results Visualization")
    logger.info("-"*70)
    
    if not run_command("python results_visualization.py", "Results visualization"):
        logger.warning("Visualization failed, but continuing...")
    
    # Step 3: Display summary
    logger.info("\n" + "-"*70)
    logger.info("STEP 3: Pipeline Summary")
    logger.info("-"*70)
    
    # Check output files
    output_files = {
        'Anomaly Scores': 'outputs/anomaly_scores.npy',
        'Anomaly Labels': 'outputs/anomaly_labels.npy',
        'Anomaly Plot': 'outputs/anomaly_plot.png',
        'Score Distribution': 'outputs/score_distribution.png',
        'Temporal Scores': 'outputs/temporal_scores.png',
    }
    
    print("\n📊 Generated Output Files:")
    print("="*70)
    
    for name, path in output_files.items():
        if os.path.exists(path):
            size = os.path.getsize(path)
            size_str = f"{size/1024:.2f} KB" if size < 1024*1024 else f"{size/(1024*1024):.2f} MB"
            print(f"  ✅ {name:<25} {size_str:>15}")
        else:
            print(f"  ❌ {name:<25} (not found)")
    
    print("="*70)
    
    # Final summary
    print("\n" + "="*70)
    print("✅ PIPELINE COMPLETE!")
    print("="*70)
    print("\n📋 Next Steps:")
    print("  1. Review outputs in outputs/ directory")
    print("  2. Check anomaly_plot.png for temporal analysis")
    print("  3. Run results_visualization.py for detailed metrics")
    print("  4. Use video_demo.py for real-time detection")
    print("\n" + "="*70 + "\n")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
