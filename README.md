# ASL Sign Language Recognition

Real-time American Sign Language fingerspelling recognition using MediaPipe and Random Forest.

## Installation

```bash
# Clone repository
git clone https://github.com/chezzijr/cv-asl.git
cd cv-asl

# Install dependencies with uv
uv sync
```

## How to Run

### Real-time Translation (Webcam)

```bash
uv run main.py
```

### Process Video File

```bash
uv run main.py --video path/to/video.mp4
```

### Adjust Confidence Threshold

```bash
uv run main.py --confidence 0.6
```

## Controls

While running:
- `q` - Quit application
- `c` - Clear output buffer
- `SPACE` - Add current prediction to output

## Training Your Own Model

This project includes a pre-trained model (`models/static_classifier.pkl`), but you can train your own using either the automated Kaggle dataset pipeline or manual data collection.

### Prerequisites

**1. Kaggle API Setup** (for automated dataset download)

Create a Kaggle account and get API credentials:
1. Go to https://www.kaggle.com/settings
2. Scroll to "API" section and click "Create New Token"
3. Move the downloaded `kaggle.json` file:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

**2. Storage Requirements**
- Download: ~2GB
- Extracted images: ~4GB
- Processed landmarks: ~50MB
- Total: ~6GB required

### Option 1: Kaggle Dataset (Recommended)

Train on 87,000 professional images with 95-98% accuracy.

**Quick Start:**
```bash
# One-command automated pipeline
bash scripts/download_and_process.sh
```

This will:
- Download the ASL Alphabet dataset from Kaggle (~2GB)
- Extract MediaPipe hand landmarks from 87,000 images (2-4 hours)
- Validate data quality
- Save to `data/processed/kaggle_landmarks.csv`

**Step-by-Step Process:**
```bash
# Step 1: Download dataset
python scripts/download_kaggle.py

# Step 2: Extract landmarks (2-4 hours, adjust workers as needed)
python scripts/preprocess_kaggle.py --workers 8

# Step 3: Validate output
python scripts/validate_dataset.py

# Step 4: Train model
python -m src.static_classifier data/processed/kaggle_landmarks.csv
```

**Training Details:**
- Algorithm: Random Forest Classifier (100 trees)
- Features: 63-dimensional normalized hand landmarks (21 landmarks × 3 coordinates)
- Classes: 29 (A-Z + space, delete, nothing)
- Train/test split: 80/20 with stratification
- Validation: 5-fold cross-validation
- Output: `models/static_classifier.pkl`

**Expected Performance:**
- Training accuracy: 98-99%
- Test accuracy: 95-98%
- Processing time: 2-4 hours (CPU), 30-60 minutes (GPU)
- Final dataset: ~80,000-85,000 samples

**Resume from Interruption:**
```bash
# If preprocessing is interrupted, resume from checkpoint
python scripts/preprocess_kaggle.py --resume
```

### Option 2: Manual Data Collection

Collect your own dataset using webcam for a personalized model.

```bash
# Launch interactive collection interface
python -m src.collect_data
```

**Instructions:**
- Follow on-screen prompts to collect samples for each letter
- Recommended: 100-200 samples per class for decent accuracy
- Output: `data/raw/asl_samples_YYYYMMDD_HHMMSS.csv`

**Train on collected data:**
```bash
python -m src.static_classifier data/raw/asl_samples_*.csv
```

**Expected Performance:**
- With 100 samples/class: ~90-95% accuracy
- With 200 samples/class: ~93-96% accuracy
- Processing time: 1-2 hours total

### Hybrid Approach

Combine Kaggle dataset with your own samples for best results:

```bash
# 1. Collect your data
python -m src.collect_data

# 2. Download and process Kaggle dataset
bash scripts/download_and_process.sh

# 3. Merge datasets
python scripts/merge_datasets.py \
    --kaggle \
    --collected data/raw/asl_samples_*.csv

# 4. Train on combined data
python -m src.static_classifier data/processed/merged_full_*.csv
```

**Expected Performance:** 98%+ accuracy with personalization to your hand

### Troubleshooting

**Kaggle API errors:**
```bash
# Verify credentials file exists
ls ~/.kaggle/kaggle.json

# Check permissions
chmod 600 ~/.kaggle/kaggle.json
```

**Memory errors during preprocessing:**
```bash
# Reduce parallel workers
python scripts/preprocess_kaggle.py --workers 2
```

**Slow processing:**
```bash
# Use all CPU cores
python scripts/preprocess_kaggle.py --workers $(nproc)
```

For detailed documentation, advanced options, and optimization tips, see [`scripts/README.md`](scripts/README.md).

## Requirements

- Python 3.12+
- Webcam (for real-time mode)
- See `pyproject.toml` for dependencies

## License

MIT License
