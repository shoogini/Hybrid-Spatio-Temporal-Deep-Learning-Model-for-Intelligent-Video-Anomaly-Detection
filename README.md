# Hybrid Video Anomaly Detection

A deep learning system for detecting anomalies in surveillance video streams, specifically trained on the UCSDped2 dataset. The system combines CNN autoencoders, ConvLSTM, and Transformer architectures for robust spatiotemporal anomaly detection.

## Features

- **Hybrid Deep Learning Architecture**: Combines CNN Autoencoder, ConvLSTM, and Temporal Transformer
- **Real-time Object Detection**: YOLOv8 integration for object tracking
- **Anomaly Scoring**: Reconstruction-based anomaly detection with temporal smoothing
- **Multi-frame Analysis**: Processes video sequences for improved accuracy
- **Video Output**: Generates annotated video with anomaly scores and tracking

## Architecture Overview

### Model Components

1. **CNN Autoencoder**: Spatial feature extraction
   - Encoder: 3→64→128→256 channels with stride-2 convolutions
   - Decoder: Symmetric upsampling to reconstruct 128x128 frames
   
2. **ConvLSTM**: Temporal modeling
   - Hidden dimension: 128
   - Captures temporal patterns in feature sequences
   
3. **Temporal Transformer**: Sequence attention
   - Self-attention over frame sequences
   - Enables long-range temporal dependencies

4. **YOLOv8**: Object detection and tracking
   - Detects objects of interest (e.g., bicycles)
   - Maintains consistent tracking across frames

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd hybrid-video-anomaly-detection
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download YOLOv8 weights (automatic on first run):
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

## Usage

### Video Demo (Real-time Anomaly Detection)

Run the demo to process video frames and generate output with anomaly scores and tracking:

```bash
python video_demo.py
```

**Configuration** (in `video_demo.py`):
- `TEST_FOLDER`: Path to test frames directory
- `MODEL_PATH`: Path to trained model checkpoint
- `SEQUENCE_LENGTH`: Number of frames for temporal analysis (default: 2)
- `ANOMALY_THRESHOLD`: Score threshold for anomaly detection (default: 0.010)
- `TARGET_CLASS`: Object class to track (default: "bicycle")

**Output**:
- `final_output.mp4`: Video with annotated detections and anomaly scores

### Testing

Evaluate model performance on test dataset:

```bash
python test.py
```

Generates anomaly scores for all test samples and saves results to `outputs/`.

### Training

Train the hybrid model on custom data:

```bash
python src/train_hybrid.py
```

**Configuration** (in `src/train_hybrid.py`):
- `TRAIN_PATH`: Path to training frames
- `IMG_SIZE`: Image resolution (default: 256x256)
- `SEQ_LEN`: Sequence length for training (default: 5)
- `EPOCHS`: Number of training epochs (default: 3)
- `BATCH_SIZE`: Batch size (default: 1)

### Evaluation & Metrics

Run comprehensive evaluation:

```bash
python evaluate/evaluate.py
```

Generates performance metrics, ROC curves, and anomaly score distributions.

## Dataset

### UCSDped2 Format

The project expects the UCSDped2 dataset structured as:

```
data/processed/
├── train/              # Normal training frames
│   ├── frame_001.jpg
│   ├── frame_002.jpg
│   └── ...
└── test/               # Test frames
    ├── frame_001.jpg
    ├── frame_002.jpg
    └── ...
```

### Data Preprocessing

Convert raw MATLAB UCSDped2 dataset:

```bash
python convert_ucsd.py
```

## Project Structure

```
hybrid-video-anomaly-detection/
├── models/                      # Neural network architectures
│   ├── hybrid_model.py         # Main hybrid model
│   ├── cnn_autoencoder.py      # Encoder/Decoder
│   ├── convlstm.py             # ConvLSTM layer
│   ├── transformer.py          # Temporal transformer
│   └── yolo_tracker.py         # YOLO integration
├── datasets/                    # Data loading
│   └── dataset.py              # VideoDataset class
├── evaluate/                    # Evaluation metrics
│   ├── evaluate.py             # Full evaluation pipeline
│   └── anomaly_score.py        # Scoring functions
├── train/                       # Training utilities
│   └── train.py                # Training loop
├── utils/                       # Utility functions
│   ├── preprocessing.py        # Image preprocessing
│   ├── losses.py               # Custom loss functions
│   ├── metrics.py              # Evaluation metrics
│   ├── optical_flow.py         # Optical flow computation
│   └── visualization.py        # Plotting utilities
├── video_demo/                  # Demo scripts
│   ├── reconstruction_demo.py  # Reconstruction visualization
│   ├── check_model.py          # Model inspection
│   ├── train_model.py          # Demo training
│   └── analyze_scores.py       # Score analysis
├── ablation/                    # Ablation studies
│   └── ablation_study.py       # Component analysis
├── notebooks/                   # Jupyter notebooks
│   └── experiments.ipynb       # Experimental analysis
├── configs/                     # Configuration files
│   └── config.yaml             # Hyperparameters
├── data/                        # Dataset directory
├── outputs/                     # Results and checkpoints
├── video_demo.py               # Main demo script
├── test.py                     # Testing script
├── main.py                     # Alternative main script
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Model Checkpoints

Pre-trained checkpoints are stored in `outputs/checkpoints/`:
- `model_epoch_1.pth` through `model_epoch_5.pth`: Epoch-wise checkpoints
- `hybrid_model.pth`: Best model for inference

## Performance Metrics

The system is evaluated on:
- **Frame-level AUC**: Area under ROC curve
- **Pixel-level AUC**: Frame-to-frame anomaly localization
- **EER**: Equal Error Rate at optimal threshold

## Troubleshooting

### Model Loading Errors

**Issue**: Shape mismatch when loading checkpoints
```
RuntimeError: Error(s) in loading state_dict for HybridModel: size mismatch for fc.weight
```

**Solution**: The model uses safe loading with shape validation. Ensure checkpoint was trained with same image size (128x128).

### Out of Memory

**Issue**: CUDA out of memory during training/inference
```bash
# Reduce batch size in config
# Or use CPU
CUDA_VISIBLE_DEVICES='' python video_demo.py
```

### No Frames Found

**Issue**: TEST_FOLDER is empty or path is incorrect
```bash
# Verify data exists
ls data/processed/test/
# Update TEST_FOLDER path in video_demo.py
```

## Configuration

Main hyperparameters in `configs/config.yaml`:

```yaml
batch_size: 8              # Training batch size
epochs: 50                 # Number of training epochs
learning_rate: 0.0001      # Optimizer learning rate
sequence_length: 10        # Temporal sequence length
image_size: 256            # Image resolution for training
```

## Advanced Usage

### Custom Inference

```python
import torch
from models.hybrid_model import HybridModel

# Load model
model = HybridModel()
state_dict = torch.load('outputs/checkpoints/model_epoch_5.pth')
model.load_state_dict(state_dict, strict=False)
model.eval()

# Run inference
with torch.no_grad():
    output = model(input_sequence)  # (B, T, C, H, W)
```

### Custom Dataset

Create a VideoDataset subclass in `datasets/dataset.py`:

```python
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, frame_dir, sequence_length=10):
        # Initialize with frame directory
        pass
    
    def __getitem__(self, idx):
        # Return (sequence, target_frame)
        pass
```

## References

- **UCSDped2 Dataset**: [UCSD Anomaly Detection](http://www.svcl.ucsd.edu/projects/anomaly/dataset.html)
- **YOLOv8**: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- **ConvLSTM**: Shi et al., "Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting"

## License

This project is provided as-is for research purposes.

## Contact & Support

For issues or questions:
1. Check the troubleshooting section above
2. Verify dataset structure and paths
3. Review error messages carefully for dimension mismatches

---

**Last Updated**: April 2026
**Status**: Active Development
