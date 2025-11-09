"""
Tempo marking detection module using OCR (pytesseract).
Detects tempo markings like Allegro, Andante, Adagio, etc.
"""

import cv2
import numpy as np
import re
try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False


# Common tempo markings to look for
TEMPO_KEYWORDS = [
    'allegro', 'andante', 'adagio', 'presto', 'largo', 'moderato',
    'vivace', 'lento', 'grave', 'prestissimo', 'larghetto',
    'andantino', 'allegretto', 'assai', 'molto', 'poco', 'piu',
    'meno', 'con', 'brio', 'fuoco', 'espressivo', 'cantabile',
    'maestoso', 'agitato', 'affettuoso', 'dolce', 'grazioso',
    'scherzando', 'sostenuto', 'risoluto', 'energico'
]


def detect_tempo_marking(binary_image, staff_info=None, debug=False):
    """
    Detect tempo marking in sheet music using OCR.

    Args:
        binary_image: Binary preprocessed image
        staff_info: Optional staff detection results (to limit search region)
        debug: If True, return additional debug info

    Returns:
        dict with keys:
            - 'tempo': Detected tempo marking string (or None)
            - 'confidence': Detection confidence (0.0 to 1.0)
            - 'position': (x, y) position of tempo marking
    """
    if not PYTESSERACT_AVAILABLE:
        return {
            'tempo': None,
            'confidence': 0.0,
            'position': None,
            'error': 'pytesseract not available'
        }

    # Define search region (top portion of image, before first staff)
    search_region = _get_tempo_search_region(binary_image, staff_info)

    # Invert for OCR (black text on white background)
    inverted = cv2.bitwise_not(search_region)

    # Enhance text for better OCR
    enhanced = _enhance_text_region(inverted)

    # Run OCR
    try:
        # Get detailed OCR results
        ocr_data = pytesseract.image_to_data(
            enhanced,
            output_type=pytesseract.Output.DICT,
            config='--psm 6'  # Assume uniform block of text
        )

        # Extract and analyze text
        full_text = ' '.join([
            word for word, conf in zip(ocr_data['text'], ocr_data['conf'])
            if conf > 0
        ]).strip()

        # Try to find tempo marking in the text
        tempo_info = _extract_tempo_from_text(full_text, ocr_data)

        return tempo_info

    except Exception as e:
        return {
            'tempo': None,
            'confidence': 0.0,
            'position': None,
            'error': str(e)
        }


def _get_tempo_search_region(binary_image, staff_info):
    """
    Get the region where tempo markings typically appear (top of score).

    Args:
        binary_image: Binary image
        staff_info: Staff detection results

    Returns:
        Cropped image region
    """
    height, width = binary_image.shape[:2]

    # If we have staff info, search above the first staff
    if staff_info and staff_info.get('staff_groups'):
        first_staff = staff_info['staff_groups'][0]
        first_line_y = first_staff[0]
        # Search from top to ~50 pixels above first staff line
        y_end = max(first_line_y - 20, height // 4)
        return binary_image[0:y_end, :]
    else:
        # Default: search top 1/4 of image
        return binary_image[0:height//4, :]


def _enhance_text_region(image):
    """
    Enhance text region for better OCR recognition.

    Args:
        image: Grayscale or binary image

    Returns:
        Enhanced image
    """
    # Scale up for better OCR
    scale_factor = 2
    height, width = image.shape[:2]
    enlarged = cv2.resize(
        image,
        (width * scale_factor, height * scale_factor),
        interpolation=cv2.INTER_CUBIC
    )

    # Apply denoising
    denoised = cv2.fastNlMeansDenoising(enlarged, h=10)

    # Increase contrast
    # Apply adaptive threshold for better text separation
    enhanced = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    return enhanced


def _extract_tempo_from_text(text, ocr_data):
    """
    Extract tempo marking from OCR text.

    Args:
        text: Full OCR text string
        ocr_data: Detailed OCR data from pytesseract

    Returns:
        Dict with tempo, confidence, and position
    """
    if not text:
        return {
            'tempo': None,
            'confidence': 0.0,
            'position': None
        }

    # Clean and normalize text
    text_lower = text.lower()
    text_lower = re.sub(r'[^\w\s\(\).-]', ' ', text_lower)

    # Look for tempo keywords
    found_keywords = []
    for keyword in TEMPO_KEYWORDS:
        if keyword in text_lower:
            found_keywords.append(keyword)

    if not found_keywords:
        # No tempo keywords found, but return the text anyway
        # (it might be a metronome marking like "♩ = 120")
        return {
            'tempo': text.strip() if text.strip() else None,
            'confidence': 0.3,
            'position': _get_text_position(ocr_data, 0)
        }

    # Extract tempo phrase (context around keywords)
    tempo_phrase = _extract_tempo_phrase(text, text_lower, found_keywords)

    # Calculate average confidence from OCR
    confidences = [c for c in ocr_data['conf'] if c > 0]
    avg_confidence = np.mean(confidences) / 100.0 if confidences else 0.0

    # Boost confidence if we found tempo keywords
    if found_keywords:
        avg_confidence = min(avg_confidence + 0.2, 1.0)

    return {
        'tempo': tempo_phrase,
        'confidence': float(avg_confidence),
        'position': _get_text_position(ocr_data, 0)
    }


def _extract_tempo_phrase(original_text, text_lower, keywords):
    """
    Extract the complete tempo phrase containing keywords.

    Args:
        original_text: Original text (with proper casing)
        text_lower: Lowercase version of text
        keywords: List of found tempo keywords

    Returns:
        Extracted tempo phrase string
    """
    # Find the position of the first keyword
    first_keyword_pos = min([text_lower.find(kw) for kw in keywords])

    # Extract a reasonable length phrase (tempo markings are usually 1-5 words)
    # Start from first keyword position and take up to 60 characters
    start = max(0, first_keyword_pos - 10)
    end = min(len(original_text), first_keyword_pos + 60)

    phrase = original_text[start:end].strip()

    # Clean up phrase boundaries (try to get complete words)
    # Find word boundaries
    if not phrase[0].isalnum() and len(phrase) > 1:
        phrase = phrase[1:]
    if not phrase[-1].isalnum() and len(phrase) > 1:
        phrase = phrase[:-1]

    return phrase


def _get_text_position(ocr_data, word_index):
    """
    Get position of detected text.

    Args:
        ocr_data: OCR data dictionary
        word_index: Index of word to get position for

    Returns:
        (x, y) tuple or None
    """
    try:
        if word_index < len(ocr_data['left']):
            x = ocr_data['left'][word_index]
            y = ocr_data['top'][word_index]
            return (x, y)
    except (KeyError, IndexError):
        pass
    return None


def detect_tempo_simple(binary_image, staff_info=None):
    """
    Simple function interface for tempo detection.

    Args:
        binary_image: Binary preprocessed image
        staff_info: Optional staff detection results

    Returns:
        Detected tempo string or None
    """
    result = detect_tempo_marking(binary_image, staff_info)
    return result.get('tempo')
