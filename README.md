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

## Requirements

- Python 3.12+
- Webcam (for real-time mode)
- See `pyproject.toml` for dependencies

## License

MIT License
