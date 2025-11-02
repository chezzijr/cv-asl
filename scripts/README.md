# Dataset Processing Scripts

This directory contains automated scripts for downloading and preprocessing the Kaggle ASL Alphabet dataset.

## Overview

Instead of manually collecting 2,600+ samples, these scripts automate the process of:
1. Downloading 87,000 images from Kaggle
2. Extracting MediaPipe hand landmarks
3. Converting to the CSV format used by the translator
4. Validating and merging datasets

## Quick Start

### Option 1: One-Command Pipeline (Easiest)

```bash
# Complete automated process
bash scripts/download_and_process.sh
```

This runs everything:
- Downloads Kaggle dataset (~2GB)
- Extracts landmarks (2-4 hours)
- Validates output
- Shows summary

### Option 2: Step-by-Step

```bash
# Step 1: Download dataset
python scripts/download_kaggle.py

# Step 2: Extract landmarks (2-4 hours)
python scripts/preprocess_kaggle.py --workers 8

# Step 3: Validate
python scripts/validate_dataset.py

# Step 4: (Optional) Merge with your data
python scripts/merge_datasets.py --kaggle --collected data/raw/your_samples.csv
```

## Prerequisites

### 1. Kaggle API Setup

You need Kaggle API credentials to download the dataset.

**Steps:**
1. Create a Kaggle account at https://www.kaggle.com
2. Go to https://www.kaggle.com/settings
3. Scroll to "API" section
4. Click "Create New Token" (downloads `kaggle.json`)
5. Move the file:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

**Alternative:** Manually create `~/.kaggle/kaggle.json`:
```json
{
  "username": "your-kaggle-username",
  "key": "your-api-key"
}
```

### 2. Install Kaggle Package

```bash
pip install kaggle
```

### 3. Storage Space

- **Download**: ~2GB
- **Extracted**: ~4GB
- **Processed landmarks**: ~50MB
- **Total**: ~6GB required

## Script Documentation

### 1. `download_kaggle.py`

Downloads and extracts the Kaggle ASL Alphabet dataset.

**Usage:**
```bash
python scripts/download_kaggle.py
```

**What it does:**
- Checks Kaggle API setup
- Downloads `grassknoted/asl-alphabet` dataset
- Extracts ZIP to `data/external/kaggle_asl_alphabet/`
- Verifies 87,000 images in 29 classes
- Cleans up ZIP file

**Output:**
- `data/external/kaggle_asl_alphabet/asl_alphabet_train/`
  - `A/` (3,000 images)
  - `B/` (3,000 images)
  - ... (26 letters + space, delete, nothing)

**Time:** 5-10 minutes

### 2. `preprocess_kaggle.py`

Extracts MediaPipe hand landmarks from images and saves to CSV.

**Usage:**
```bash
# Basic usage
python scripts/preprocess_kaggle.py

# With options
python scripts/preprocess_kaggle.py --workers 8 --resume

# Custom output
python scripts/preprocess_kaggle.py --output data/my_landmarks.csv
```

**Options:**
- `--workers N`: Number of parallel workers (default: CPU count)
- `--resume`: Resume from checkpoint (skip processed images)
- `--output PATH`: Output CSV file

**What it does:**
- Loads images batch-by-batch
- Runs MediaPipe hand detection
- Extracts 21 hand landmarks (x, y, z)
- Normalizes using FeatureExtractor
- Converts to 63-feature vectors
- Saves to CSV matching your format

**Output:**
- `data/processed/kaggle_landmarks.csv` (~50MB)
- `logs/preprocessing.log`

**Performance:**
- Success rate: ~95-98% (some images fail hand detection)
- Expected output: 80,000-85,000 samples
- Time: 2-4 hours (CPU), 30-60 minutes (GPU)

**Resume Feature:**
If interrupted, use `--resume` to continue from checkpoint:
```bash
python scripts/preprocess_kaggle.py --resume
```

### 3. `validate_dataset.py`

Validates CSV format and data quality.

**Usage:**
```bash
# Validate default dataset
python scripts/validate_dataset.py

# Validate custom dataset
python scripts/validate_dataset.py path/to/dataset.csv

# Generate report
python scripts/validate_dataset.py --report validation_report.txt
```

**What it checks:**
- ✓ CSV structure (63 features, label, timestamp)
- ✓ Class distribution (29 classes expected)
- ✓ Missing or invalid values
- ✓ Feature value ranges
- ✓ Statistical properties
- ✓ Class balance

**Output:**
```
Structure Validation
✓ All required columns present (65 columns)
✓ Correct feature dimension (63 features)

Class Distribution
Total classes: 29
✓ Classes are reasonably balanced

Data Quality
✓ No missing values
✓ No infinite values
✓ All features have variation

✓ Validation PASSED
```

### 4. `merge_datasets.py`

Combines multiple datasets (Kaggle + manually collected).

**Usage:**
```bash
# Merge Kaggle with collected data
python scripts/merge_datasets.py \
    --kaggle \
    --collected data/raw/asl_samples_20251101_HHMMSS.csv

# Merge specific files
python scripts/merge_datasets.py dataset1.csv dataset2.csv

# With class balancing
python scripts/merge_datasets.py \
    --kaggle \
    --collected data/raw/my_data.csv \
    --balance downsample

# Custom train/test split
python scripts/merge_datasets.py \
    --kaggle \
    --split 0.3  # 30% test set
```

**Options:**
- `--kaggle`: Include Kaggle landmarks dataset
- `--collected PATH`: Include manually collected dataset
- `--balance {downsample,upsample,none}`: Class balancing
- `--split RATIO`: Test set ratio (default: 0.2)
- `--output DIR`: Output directory

**Balancing Methods:**
- `downsample`: Reduce majority classes to match smallest
- `upsample`: Increase minority classes to match largest
- `none`: No balancing (default)

**Output:**
- `data/processed/merged_train_YYYYMMDD_HHMMSS.csv`
- `data/processed/merged_test_YYYYMMDD_HHMMSS.csv`
- `data/processed/merged_full_YYYYMMDD_HHMMSS.csv`

### 5. `download_and_process.sh`

One-command pipeline that runs everything.

**Usage:**
```bash
# Full pipeline
bash scripts/download_and_process.sh

# Skip download (if already downloaded)
bash scripts/download_and_process.sh --skip-download

# Specify workers
bash scripts/download_and_process.sh --workers 16
```

**What it does:**
1. Checks dependencies
2. Downloads dataset (unless --skip-download)
3. Extracts landmarks
4. Validates output
5. Shows summary

**Options:**
- `--skip-download`: Use existing downloaded data
- `--workers N`: Number of parallel workers

## Typical Workflow

### Scenario 1: Pure Kaggle Dataset

```bash
# 1. Run complete pipeline
bash scripts/download_and_process.sh

# 2. Train model
python -m src.static_classifier data/processed/kaggle_landmarks.csv

# 3. Run translator
python main.py
```

**Time:** 3-5 hours total
**Result:** ~80k training samples, 95-99% accuracy

### Scenario 2: Hybrid (Kaggle + Your Data)

```bash
# 1. Collect your data first (optional but recommended)
python -m src.collect_data  # Collect 50-100 samples per letter

# 2. Download and process Kaggle
bash scripts/download_and_process.sh

# 3. Merge datasets
python scripts/merge_datasets.py \
    --kaggle \
    --collected data/raw/asl_samples_*.csv \
    --output data/processed

# 4. Train on combined data
python -m src.static_classifier data/processed/merged_full_*.csv

# 5. Run translator
python main.py
```

**Time:** 4-6 hours total
**Result:** ~80k+ samples, personalized + generalized, 98%+ accuracy

### Scenario 3: Manual Collection Only

```bash
# 1. Collect your own data
python -m src.collect_data  # Collect 100-200 samples per letter

# 2. Train model
python -m src.static_classifier data/raw/asl_samples_*.csv

# 3. Run translator
python main.py
```

**Time:** 2-3 hours total
**Result:** ~2.6k samples, personalized to your hand, 90-95% accuracy

## Troubleshooting

### Kaggle API Errors

**Error:** `OSError: Could not find kaggle.json`

**Solution:**
```bash
# Check if file exists
ls ~/.kaggle/kaggle.json

# If not, create it manually
mkdir -p ~/.kaggle
nano ~/.kaggle/kaggle.json
# Paste credentials, save, exit

chmod 600 ~/.kaggle/kaggle.json
```

**Error:** `403 Forbidden`

**Solution:** Your API credentials are invalid. Regenerate them:
1. Go to https://www.kaggle.com/settings
2. Click "Create New API Token"
3. Replace `~/.kaggle/kaggle.json`

### Preprocessing Errors

**Error:** `No hand detected` for many images

**Solution:** This is normal! ~5% of images fail detection. Script continues automatically.

**Error:** `MemoryError`

**Solution:** Reduce workers:
```bash
python scripts/preprocess_kaggle.py --workers 2
```

**Slow processing:**

**Solution:** Enable GPU support (if available):
```bash
# Check GPU
python -c "import cv2; print(cv2.cuda.getCudaEnabledDeviceCount())"

# Install GPU packages
pip install tensorflow[and-cuda]
```

### Validation Errors

**Error:** `Class imbalance detected`

**Solution:** Use balancing when merging:
```bash
python scripts/merge_datasets.py --balance downsample ...
```

**Error:** `Extreme values detected`

**Solution:** Check normalization. May indicate corrupted data.

## Performance Optimization

### Faster Preprocessing

**Multi-core CPU:**
```bash
# Use all cores
python scripts/preprocess_kaggle.py --workers $(nproc)

# Or specific number
python scripts/preprocess_kaggle.py --workers 16
```

**GPU Acceleration:**
```bash
# Install CUDA-enabled OpenCV (if available)
pip install opencv-contrib-python
```

**Resume from Interruption:**
```bash
# If process is interrupted, resume:
python scripts/preprocess_kaggle.py --resume
```

### Storage Optimization

**Delete raw images after processing:**
```bash
# After successful preprocessing
rm -rf data/external/kaggle_asl_alphabet/
```

Saves ~4GB of storage. You can always re-download.

**Compress CSV:**
```bash
gzip data/processed/kaggle_landmarks.csv
# Creates kaggle_landmarks.csv.gz (~10MB instead of 50MB)

# Decompress when needed
gunzip data/processed/kaggle_landmarks.csv.gz
```

## Expected Results

### Dataset Statistics

After preprocessing, you should have:

```
Total samples: ~82,000
Classes: 29 (26 letters + space, delete, nothing)
Success rate: 95-98%

Samples per class:
         A: 2,850
         B: 2,890
         C: 2,870
         ...
    delete: 2,900
   nothing: 2,880
     space: 2,910
```

### Training Performance

**Expected accuracy** (after training on Kaggle dataset):
- Training accuracy: 98-99%
- Test accuracy: 95-98%
- Cross-validation: 96-98%

**Common confusions:**
- M ↔ N (similar hand shapes)
- S ↔ A (similar fist positions)
- T ↔ D (similar thumb positions)

### File Sizes

```
data/external/kaggle_asl_alphabet/  ~4GB (images)
data/processed/kaggle_landmarks.csv ~50MB (landmarks)
logs/preprocessing.log              ~5MB (logs)
```

## License

The Kaggle ASL Alphabet dataset is licensed under **CC0 (Public Domain)**. You can use it freely for any purpose.

**Dataset Citation:**
```
ASL Alphabet Dataset
Source: Kaggle (grassknoted/asl-alphabet)
License: CC0 1.0 Universal (Public Domain)
URL: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
```

## Support

If you encounter issues:

1. Check this README troubleshooting section
2. Review `logs/preprocessing.log` for errors
3. Validate your Kaggle API setup
4. Open an issue on GitHub

## Additional Resources

- [Kaggle ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- [MediaPipe Hands Documentation](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- [Main Project README](../README.md)
