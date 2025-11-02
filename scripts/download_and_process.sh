#!/bin/bash
#
# Complete Kaggle ASL Dataset Pipeline
#
# This script automates the entire process:
# 1. Download Kaggle ASL Alphabet dataset
# 2. Extract MediaPipe hand landmarks
# 3. Validate the processed dataset
# 4. Generate summary report
#
# Usage:
#   bash scripts/download_and_process.sh [--skip-download] [--workers N]
#

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Configuration
WORKERS=${WORKERS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}
SKIP_DOWNLOAD=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-download)
            SKIP_DOWNLOAD=true
            shift
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--skip-download] [--workers N]"
            exit 1
            ;;
    esac
done

# Banner
echo "================================================================"
echo "  Kaggle ASL Dataset - Complete Processing Pipeline"
echo "================================================================"
echo ""
echo "Configuration:"
echo "  Workers: $WORKERS"
echo "  Skip download: $SKIP_DOWNLOAD"
echo ""

# Check Python
if ! command -v python &> /dev/null; then
    echo -e "${RED}✗ Python not found${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Python found: $(python --version)${NC}"

# Check dependencies
echo ""
echo "Checking dependencies..."
python -c "import mediapipe, cv2, pandas, numpy" 2>/dev/null
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ All dependencies installed${NC}"
else
    echo -e "${RED}✗ Missing dependencies${NC}"
    echo "Installing required packages..."
    pip install mediapipe opencv-python pandas numpy tqdm scikit-learn
fi

# Step 1: Download dataset
if [ "$SKIP_DOWNLOAD" = false ]; then
    echo ""
    echo "================================================================"
    echo "Step 1: Downloading Kaggle Dataset"
    echo "================================================================"
    python scripts/download_kaggle.py
    if [ $? -ne 0 ]; then
        echo -e "${RED}✗ Download failed${NC}"
        exit 1
    fi
else
    echo ""
    echo "================================================================"
    echo "Step 1: Skipping download (using existing data)"
    echo "================================================================"
fi

# Step 2: Extract landmarks
echo ""
echo "================================================================"
echo "Step 2: Extracting Hand Landmarks"
echo "================================================================"
echo "This will take 2-4 hours depending on your CPU..."
echo ""

START_TIME=$(date +%s)

python scripts/preprocess_kaggle.py --workers "$WORKERS"
if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Preprocessing failed${NC}"
    exit 1
fi

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))

echo ""
echo -e "${GREEN}✓ Landmark extraction complete${NC}"
echo "Processing time: ${HOURS}h ${MINUTES}m"

# Step 3: Validate dataset
echo ""
echo "================================================================"
echo "Step 3: Validating Dataset"
echo "================================================================"
python scripts/validate_dataset.py data/processed/kaggle_landmarks.csv
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}⚠ Validation warnings (check above)${NC}"
else
    echo -e "${GREEN}✓ Validation passed${NC}"
fi

# Step 4: Summary
echo ""
echo "================================================================"
echo "Pipeline Complete!"
echo "================================================================"
echo ""
echo -e "${GREEN}✓ Dataset ready for training!${NC}"
echo ""
echo "Next steps:"
echo "  1. Train model:"
echo "     python -m src.static_classifier data/processed/kaggle_landmarks.csv"
echo ""
echo "  2. Run translator:"
echo "     python main.py"
echo ""
echo "  3. (Optional) Merge with your collected data:"
echo "     python scripts/merge_datasets.py --kaggle --collected data/raw/your_data.csv"
echo ""

# Output file info
if [ -f "data/processed/kaggle_landmarks.csv" ]; then
    FILE_SIZE=$(du -h data/processed/kaggle_landmarks.csv | cut -f1)
    LINE_COUNT=$(wc -l < data/processed/kaggle_landmarks.csv)
    echo "Dataset file:"
    echo "  Path: data/processed/kaggle_landmarks.csv"
    echo "  Size: $FILE_SIZE"
    echo "  Samples: $((LINE_COUNT - 1))"
    echo ""
fi

echo "================================================================"
