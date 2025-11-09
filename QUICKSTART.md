# Quick Start Guide

## Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dynamics templates (required for dynamics detection)
python generate_templates.py
```

## Quick Test

### Option 1: Using a Real Sheet Music Image

If you have a sheet music image:

```bash
python run.py --image your_sheet_music.jpg --out results.json
```

### Option 2: Testing Individual Modules

```python
# Test preprocessing
from lite_omr.preprocess import preprocess_image

preprocessed = preprocess_image('your_image.jpg')
print("Preprocessing complete!")

# Test staff detection
from lite_omr.staff_detection import detect_staff_lines

staff_info = detect_staff_lines(preprocessed['deskewed'])
print(f"Detected {len(staff_info['staff_groups'])} staves")

# Test texture classification
from lite_omr.texture import classify_texture

texture_info = classify_texture(preprocessed['deskewed'], staff_info)
print(f"Density: {texture_info['density_class']}")
```

## Expected Output

Running the CLI will produce a JSON file like:

```json
{
  "staff_info": {
    "num_staff_lines": 10,
    "num_staves": 2,
    "staff_spacing": 11.5,
    "staff_height": 46.0
  },
  "texture": {
    "density_class": "medium",
    "black_pixel_ratio": 0.0823,
    "complexity_score": 32.15
  },
  "dynamics": ["f", "p"],
  "tempo": null
}
```

## Troubleshooting

### No Dynamics Detected

If no dynamics are detected:
1. Ensure you ran `python generate_templates.py`
2. Try lowering the threshold: `--threshold 0.5`
3. Check that templates exist in `lite_omr/templates/`

### No Staves Detected

If staff detection fails:
1. Check image quality (high contrast needed)
2. Ensure the image is not too skewed
3. Verify the image contains actual staff lines

### Import Errors

If you see `ModuleNotFoundError`:
```bash
pip install -r requirements.txt
```

Make sure you have Python 3.7+ installed.
