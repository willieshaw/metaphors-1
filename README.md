# Lite OMR - Lightweight Optical Music Recognition

A minimal system for extracting features from sheet music images using OpenCV and computer vision techniques.

## Features

Lite OMR extracts four main types of features from sheet music photographs:

1. **Staff Geometry**
   - Staff line positions and spacing
   - Number of staves detected (supports multiple staves per page)
   - Staff height measurements
   - Improved filtering to distinguish staff lines from barlines and other elements

2. **Texture/Density Classification**
   - Classifies music as sparse, medium, or dense
   - Calculates black pixel ratios
   - Estimates complexity scores

3. **Tempo Marking Detection** (NEW)
   - Detects tempo markings using OCR
   - Recognizes common tempo terms: Allegro, Andante, Adagio, Presto, etc.
   - Detects character markings: affettuoso, con brio, dolce, etc.

4. **Dynamics Detection**
   - Detects dynamics symbols: f, ff, fff, p, pp, ppp, mf, mp, sf, fp, (p), (f)
   - Hybrid approach: template matching + OCR for robust detection
   - Handles parenthesized dynamics like (p) and (f)
   - Returns ordered list of detected symbols

## Installation

### Requirements

- Python 3.7+
- OpenCV
- NumPy
- pytesseract (required for tempo and dynamics OCR detection)

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Generate dynamics templates (required for dynamics detection)
python generate_templates.py
```

## Usage

### Basic Usage

```bash
python run.py --image path/to/sheet_music.jpg --out output.json
```

### Command Line Options

- `--image PATH`: Path to input sheet music image (required)
- `--out PATH`: Path to output JSON file (required)
- `--threshold FLOAT`: Dynamics detection threshold, 0.0-1.0 (default: 0.7)
- `--debug`: Enable debug mode with verbose output
- `--visualize PATH`: Save visualization image showing detections

### Example

```bash
python run.py --image examples/beethoven.jpg --out results.json --visualize debug.png
```

## Output Format

The tool outputs a JSON file with the following structure:

```json
{
  "input_file": "/path/to/input.jpg",
  "staff_info": {
    "num_staff_lines": 20,
    "num_staves": 4,
    "staff_spacing": 12.5,
    "staff_height": 50.0
  },
  "texture": {
    "density_class": "medium",
    "black_pixel_ratio": 0.1234,
    "complexity_score": 45.67
  },
  "dynamics": ["p", "f", "mf"],
  "tempo": "Allegro affettuoso (Lively with tender expression)",
  "metadata": {
    "version": "0.1.0",
    "detection_threshold": 0.7
  }
}
```

## Project Structure

```
lite_omr/
├── __init__.py              # Package initialization
├── preprocess.py            # Image preprocessing (grayscale, threshold, deskew)
├── staff_detection.py       # Staff line detection (Hough transform, improved filtering)
├── texture.py               # Density/texture classification
├── tempo.py                 # Tempo marking detection (OCR-based)
├── dynamics.py              # Dynamics symbol detection (template + OCR hybrid)
├── utils.py                 # Utility functions and visualization
└── templates/               # Template images for dynamics symbols (optional)
    ├── f.png
    ├── ff.png
    ├── p.png
    └── ...

run.py                       # Main CLI script
generate_templates.py        # Template generation script
requirements.txt             # Python dependencies
README.md                    # This file
```

## How It Works

### 1. Preprocessing

- **Grayscale Conversion**: Converts input image to grayscale
- **Binarization**: Applies Otsu's thresholding for clean black/white image
- **Deskewing**: Automatically detects and corrects image rotation

### 2. Staff Detection

- **Morphological Enhancement**: Uses horizontal kernels to enhance staff lines
- **Hough Line Transform**: Detects horizontal lines in the image
- **Line Clustering**: Groups nearby lines and identifies 5-line staves
- **Geometry Calculation**: Computes staff spacing and heights

### 3. Texture Classification

- **Pixel Density**: Calculates ratio of black (notation) pixels
- **Connected Components**: Counts musical symbols/notes
- **Complexity Analysis**: Uses edge detection and variance measures
- **Classification**: Categorizes as sparse/medium/dense based on weighted metrics

### 4. Dynamics Detection

- **Template Matching**: Uses OpenCV's `matchTemplate` with normalized correlation
- **Multi-Scale Search**: Searches at different scales (0.8x, 1.0x, 1.2x, 1.5x)
- **Non-Maximum Suppression**: Removes overlapping detections using IoU threshold
- **Symbol Recognition**: Detects f, ff, fff, p, pp, ppp, mf, mp, sf, fp

## TODOs and Future Enhancements

### High Priority
- [ ] Improve dynamics template quality (use music fonts like Bravura)
- [ ] Add note head detection and counting
- [ ] Implement tempo marking detection
- [ ] Support for time signature detection

### Medium Priority
- [ ] Detect clefs (treble, bass, alto, tenor)
- [ ] Detect key signatures (sharps/flats count)
- [ ] Implement crescendo/diminuendo detection (hairpins)
- [ ] Add articulation mark detection (staccato, accent, etc.)

### Low Priority
- [ ] Measure line detection
- [ ] Rhythm complexity analysis (beams, stems)
- [ ] Support for tablature notation
- [ ] Multi-page PDF processing
- [ ] Web interface for interactive analysis

### Technical Improvements
- [ ] Add unit tests for all modules
- [ ] Improve deskewing algorithm for heavily rotated images
- [ ] Optimize performance for large images
- [ ] Add confidence calibration for detections
- [ ] Support for more image formats
- [ ] GPU acceleration for template matching

## Limitations

- **Template Matching**: Dynamics detection relies on simple text-based templates. Real sheet music uses specialized music fonts (e.g., Bravura, Emmentaler) which may not match well.
- **Staff Detection**: Works best with clean, high-contrast images. May struggle with:
  - Low-quality scans or photos
  - Heavily curved staves
  - Non-standard staff configurations
- **No Pitch Information**: Current version does not detect note pitches or rhythmic values
- **No Temporal Ordering**: Dynamics are detected but not ordered by musical time

## Tips for Best Results

1. **Image Quality**: Use high-resolution images (300+ DPI recommended)
2. **Lighting**: Ensure even lighting without shadows or glare
3. **Alignment**: Keep the camera parallel to the page to minimize perspective distortion
4. **Contrast**: Clean, high-contrast images work best (black notation on white paper)
5. **Templates**: Regenerate templates if using different sheet music styles

## Contributing

This is a minimal scaffold for educational purposes. Key areas for contribution:

- Better template generation using music fonts
- Improved staff line detection for challenging images
- Additional symbol detection (clefs, accidentals, etc.)
- Performance optimization
- Test suite development

## License

This project is provided as-is for educational and research purposes.

## References

- OpenCV Documentation: https://docs.opencv.org/
- Hough Line Transform: https://en.wikipedia.org/wiki/Hough_transform
- Template Matching: https://docs.opencv.org/master/d4/dc6/tutorial_py_template_matching.html
- OMR Research: Audiveris, OMR literature

## Acknowledgments

Built using:
- OpenCV for computer vision operations
- NumPy for numerical computations
- pytesseract for future OCR capabilities
