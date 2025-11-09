# Testing Instructions for Lite OMR

## Step-by-Step Testing Guide

### Prerequisites Check

**Step 1: Verify Python Version**
```bash
python3 --version
# Should show Python 3.7 or higher
```

---

## Option A: Quick Test (No Real Sheet Music Needed)

### Step 2A: Install Dependencies
```bash
cd /home/user/metaphors-1
pip3 install -r requirements.txt
```

### Step 3A: Generate Templates
```bash
python3 generate_templates.py
```
**Expected output:**
```
Generating dynamics templates in: /home/user/metaphors-1/lite_omr/templates
Created template: /home/user/metaphors-1/lite_omr/templates/f.png
Created template: /home/user/metaphors-1/lite_omr/templates/ff.png
...
Template generation complete!
```

### Step 4A: Create a Simple Test Image
```bash
# Create a test directory
mkdir -p test_images

# Generate a simple test image with staff lines using Python
python3 << 'PYTHON_SCRIPT'
import cv2
import numpy as np

# Create blank white image
img = np.ones((600, 800, 3), dtype=np.uint8) * 255

# Draw 5 staff lines (simulate a musical staff)
staff_spacing = 15
start_y = 200
for i in range(5):
    y = start_y + (i * staff_spacing)
    cv2.line(img, (50, y), (750, y), (0, 0, 0), 2)

# Add some random "notes" (circles)
for x in [100, 200, 300, 400, 500]:
    y = start_y + (2 * staff_spacing) + np.random.randint(-20, 20)
    cv2.circle(img, (x, y), 6, (0, 0, 0), -1)

# Save the test image
cv2.imwrite('test_images/simple_test.jpg', img)
print("Created test_images/simple_test.jpg")
PYTHON_SCRIPT
```

### Step 5A: Run the OMR System
```bash
python3 run.py --image test_images/simple_test.jpg --out test_images/results.json --visualize test_images/visualization.png
```

### Step 6A: Verify the Output
```bash
# Check that output files were created
ls -lh test_images/

# View the JSON results
cat test_images/results.json

# Pretty print JSON
python3 -m json.tool test_images/results.json
```

**Expected output structure:**
```json
{
  "input_file": "...",
  "staff_info": {
    "num_staff_lines": 5,
    "num_staves": 1,
    "staff_spacing": 15.0
  },
  "texture": {
    "density_class": "sparse",
    "black_pixel_ratio": 0.0123,
    "complexity_score": 12.34
  },
  "dynamics": [],
  "tempo": null
}
```

---

## Option B: Test with Real Sheet Music

### Step 2B: Install Dependencies
```bash
cd /home/user/metaphors-1
pip3 install -r requirements.txt
```

### Step 3B: Generate Templates
```bash
python3 generate_templates.py
```

### Step 4B: Get Sheet Music Images

**Option 1: Download from IMSLP (public domain)**
```bash
mkdir -p test_images
cd test_images

# Example: Download a public domain score
# You can use wget or curl to download from IMSLP or other sources
# Example URL (replace with actual public domain sheet music):
# wget https://example.com/sheet_music.jpg -O beethoven_sample.jpg
```

**Option 2: Use your own sheet music photo**
- Take a photo of any sheet music with your phone
- Transfer it to: `/home/user/metaphors-1/test_images/my_music.jpg`
- Make sure it's clear, well-lit, and staff lines are visible

### Step 5B: Run the OMR System
```bash
cd /home/user/metaphors-1

# Replace 'my_music.jpg' with your actual filename
python3 run.py \
  --image test_images/my_music.jpg \
  --out test_images/results.json \
  --visualize test_images/visualization.png \
  --debug
```

### Step 6B: Analyze Results
```bash
# View results
python3 -m json.tool test_images/results.json

# If you created a visualization, you can view it
# (If you have a GUI environment)
# Or copy it to view elsewhere
```

---

## Testing Individual Modules

### Step 7: Test Preprocessing Module
```bash
python3 << 'PYTHON_TEST'
from lite_omr.preprocess import preprocess_image
import sys

try:
    # Test preprocessing
    result = preprocess_image('test_images/simple_test.jpg')
    print("✓ Preprocessing successful!")
    print(f"  - Original shape: {result['original'].shape}")
    print(f"  - Gray shape: {result['gray'].shape}")
    print(f"  - Binary shape: {result['binary'].shape}")
    print(f"  - Deskewed shape: {result['deskewed'].shape}")
except Exception as e:
    print(f"✗ Preprocessing failed: {e}")
    sys.exit(1)
PYTHON_TEST
```

### Step 8: Test Staff Detection Module
```bash
python3 << 'PYTHON_TEST'
from lite_omr.preprocess import preprocess_image
from lite_omr.staff_detection import detect_staff_lines

try:
    preprocessed = preprocess_image('test_images/simple_test.jpg')
    staff_info = detect_staff_lines(preprocessed['deskewed'])

    print("✓ Staff detection successful!")
    print(f"  - Staff lines detected: {len(staff_info['staff_lines'])}")
    print(f"  - Complete staves: {len(staff_info['staff_groups'])}")
    print(f"  - Staff spacing: {staff_info['staff_spacing']:.2f} pixels")
    print(f"  - Staff height: {staff_info['staff_height']:.2f} pixels")
except Exception as e:
    print(f"✗ Staff detection failed: {e}")
PYTHON_TEST
```

### Step 9: Test Texture Classification
```bash
python3 << 'PYTHON_TEST'
from lite_omr.preprocess import preprocess_image
from lite_omr.staff_detection import detect_staff_lines
from lite_omr.texture import classify_texture

try:
    preprocessed = preprocess_image('test_images/simple_test.jpg')
    staff_info = detect_staff_lines(preprocessed['deskewed'])
    texture_info = classify_texture(preprocessed['deskewed'], staff_info)

    print("✓ Texture classification successful!")
    print(f"  - Density class: {texture_info['density_class']}")
    print(f"  - Black pixel ratio: {texture_info['black_pixel_ratio']:.4f}")
    print(f"  - Note density: {texture_info['note_density']:.2f}")
    print(f"  - Complexity score: {texture_info['complexity_score']:.2f}")
except Exception as e:
    print(f"✗ Texture classification failed: {e}")
PYTHON_TEST
```

### Step 10: Test Dynamics Detection
```bash
python3 << 'PYTHON_TEST'
from lite_omr.preprocess import preprocess_image
from lite_omr.dynamics import detect_dynamics_simple

try:
    preprocessed = preprocess_image('test_images/simple_test.jpg')
    detections = detect_dynamics_simple(preprocessed['deskewed'], threshold=0.7)

    print("✓ Dynamics detection successful!")
    print(f"  - Detections found: {len(detections)}")

    if detections:
        for det in detections:
            print(f"    - {det['symbol']} at position {det['position']} (confidence: {det['confidence']:.3f})")
    else:
        print("  - No dynamics symbols detected (expected for simple test image)")
except Exception as e:
    print(f"✗ Dynamics detection failed: {e}")
PYTHON_TEST
```

---

## Verification Checklist

After running tests, verify:

- [ ] **Templates Created**: Check `lite_omr/templates/*.png` files exist
  ```bash
  ls -la lite_omr/templates/
  ```

- [ ] **Output JSON Valid**: Results file is valid JSON
  ```bash
  python3 -m json.tool test_images/results.json > /dev/null && echo "✓ Valid JSON"
  ```

- [ ] **Required Keys Present**: JSON contains all expected keys
  ```bash
  python3 << 'CHECK'
  import json
  with open('test_images/results.json') as f:
      data = json.load(f)
  required_keys = ['staff_info', 'texture', 'dynamics', 'tempo', 'metadata']
  for key in required_keys:
      assert key in data, f"Missing key: {key}"
      print(f"✓ {key} present")
  print("\n✓ All required keys present!")
  CHECK
  ```

- [ ] **Visualization Created**: If --visualize was used
  ```bash
  file test_images/visualization.png
  ```

---

## Troubleshooting

### Problem: "No module named 'cv2'"
**Solution:**
```bash
pip3 install opencv-python
# or
pip3 install -r requirements.txt
```

### Problem: "No staff lines detected"
**Solution:**
- Check that your image actually contains staff lines
- Ensure good contrast (black lines on white background)
- Try with a clearer image
- Enable debug mode: `--debug`

### Problem: "No dynamics detected"
**Solution:**
- This is normal for simple test images
- Make sure templates were generated: `python3 generate_templates.py`
- Try lowering threshold: `--threshold 0.5`
- Use real sheet music with dynamics markings (f, p, mf, etc.)

### Problem: Template generation fails
**Solution:**
```bash
# Check OpenCV installation
python3 -c "import cv2; print(cv2.__version__)"

# Reinstall if needed
pip3 install --upgrade opencv-python
```

---

## Advanced Testing

### Test with Different Thresholds
```bash
for threshold in 0.5 0.6 0.7 0.8 0.9; do
    echo "Testing with threshold: $threshold"
    python3 run.py \
        --image test_images/simple_test.jpg \
        --out test_images/results_${threshold}.json \
        --threshold $threshold
done
```

### Batch Testing Multiple Images
```bash
# If you have multiple test images
for img in test_images/*.jpg; do
    basename=$(basename "$img" .jpg)
    echo "Processing: $basename"
    python3 run.py \
        --image "$img" \
        --out "test_images/${basename}_results.json"
done
```

### Performance Testing
```bash
time python3 run.py --image test_images/simple_test.jpg --out /tmp/results.json
```

---

## Expected Test Results

### For Simple Test Image (Generated):
- **Staff lines**: 5 detected
- **Staves**: 1 complete staff
- **Density**: sparse
- **Dynamics**: 0 (none in simple image)

### For Real Sheet Music:
- **Staff lines**: Multiple (10, 15, 20+)
- **Staves**: 2-4+ complete staves
- **Density**: sparse/medium/dense depending on music
- **Dynamics**: Variable (if present and templates match well)

---

## Success Criteria

Your test is successful if:

1. ✓ All dependencies install without errors
2. ✓ Templates are generated (10 PNG files in lite_omr/templates/)
3. ✓ CLI runs without crashing
4. ✓ Output JSON file is created and valid
5. ✓ JSON contains all required keys
6. ✓ Staff detection finds at least some lines (for images with staff lines)
7. ✓ Texture classification returns a valid density class
8. ✓ No Python exceptions or stack traces

---

## Getting Help

If tests fail:
1. Check the error message carefully
2. Verify all dependencies are installed
3. Ensure Python 3.7+ is being used
4. Try the simple test first before real sheet music
5. Enable debug mode for more information: `--debug`

---

## Next Steps After Testing

Once basic tests pass:
- Try with various sheet music styles
- Experiment with different threshold values
- Test on high-resolution scans vs. phone photos
- Compare sparse vs. dense musical passages
- Test with music containing clear dynamics markings
