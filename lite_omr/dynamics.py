"""
Dynamics symbol detection module using multi-scale template matching and OCR.
Detects dynamics markings like f, ff, p, pp, mf, mp, etc.
"""

import cv2
import numpy as np
import os
import re

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False


class DynamicsDetector:
    """
    Detector for dynamics symbols using template matching with NMS.
    """

    def __init__(self, templates_dir=None):
        """
        Initialize dynamics detector.

        Args:
            templates_dir: Directory containing template images
        """
        if templates_dir is None:
            # Use default templates directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            templates_dir = os.path.join(current_dir, 'templates')

        self.templates_dir = templates_dir
        self.templates = self._load_templates()

    def _load_templates(self):
        """
        Load template images for dynamics symbols.

        Returns:
            Dict mapping symbol names to template images
        """
        templates = {}
        symbol_names = ['f', 'ff', 'fff', 'p', 'pp', 'ppp', 'mf', 'mp', 'sf', 'fp']

        for symbol in symbol_names:
            template_path = os.path.join(self.templates_dir, f'{symbol}.png')
            if os.path.exists(template_path):
                template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
                if template is not None:
                    # Ensure binary template
                    _, template = cv2.threshold(template, 127, 255, cv2.THRESH_BINARY)
                    templates[symbol] = template

        return templates

    def detect_dynamics(self, binary_image, threshold=0.7, scales=None):
        """
        Detect dynamics symbols in sheet music image.

        Args:
            binary_image: Binary preprocessed image
            threshold: Matching threshold (0.0 to 1.0)
            scales: List of scale factors for multi-scale matching

        Returns:
            List of detected dynamics, each a dict with:
                - 'symbol': Symbol name (e.g., 'f', 'pp')
                - 'position': (x, y) top-left corner
                - 'confidence': Matching confidence score
                - 'bbox': (x, y, w, h) bounding box
        """
        if scales is None:
            scales = [0.8, 1.0, 1.2, 1.5]

        all_detections = []

        # Invert image for matching (black symbols on white background)
        inverted = cv2.bitwise_not(binary_image)

        for symbol_name, template in self.templates.items():
            # Multi-scale template matching
            detections = self._multi_scale_match(
                inverted, template, symbol_name, scales, threshold
            )
            all_detections.extend(detections)

        # Apply non-maximum suppression to remove overlapping detections
        filtered_detections = self._non_maximum_suppression(
            all_detections, overlap_threshold=0.5
        )

        # Sort by vertical position (top to bottom)
        filtered_detections.sort(key=lambda d: d['position'][1])

        return filtered_detections

    def _multi_scale_match(self, image, template, symbol_name, scales, threshold):
        """
        Perform template matching at multiple scales.

        Args:
            image: Input image
            template: Template image
            symbol_name: Name of the symbol
            scales: List of scale factors
            threshold: Matching threshold

        Returns:
            List of detections at all scales
        """
        detections = []
        (tH, tW) = template.shape[:2]

        for scale in scales:
            # Resize template
            scaled_w = int(tW * scale)
            scaled_h = int(tH * scale)

            if scaled_w <= 0 or scaled_h <= 0:
                continue

            resized_template = cv2.resize(
                template, (scaled_w, scaled_h),
                interpolation=cv2.INTER_AREA
            )

            # Skip if template is larger than image
            if resized_template.shape[0] > image.shape[0] or \
               resized_template.shape[1] > image.shape[1]:
                continue

            # Perform template matching
            result = cv2.matchTemplate(
                image, resized_template,
                cv2.TM_CCOEFF_NORMED
            )

            # Find locations above threshold
            locations = np.where(result >= threshold)

            for pt in zip(*locations[::-1]):
                confidence = result[pt[1], pt[0]]
                detections.append({
                    'symbol': symbol_name,
                    'position': pt,
                    'confidence': float(confidence),
                    'bbox': (pt[0], pt[1], scaled_w, scaled_h),
                    'scale': scale
                })

        return detections

    def _non_maximum_suppression(self, detections, overlap_threshold=0.5):
        """
        Apply non-maximum suppression to remove overlapping detections.

        Args:
            detections: List of detection dictionaries
            overlap_threshold: IoU threshold for suppression

        Returns:
            Filtered list of detections
        """
        if len(detections) == 0:
            return []

        # Sort by confidence (descending)
        detections = sorted(detections, key=lambda d: d['confidence'], reverse=True)

        keep = []

        while detections:
            # Take the detection with highest confidence
            best = detections.pop(0)
            keep.append(best)

            # Remove detections that overlap significantly with the best
            detections = [
                d for d in detections
                if self._calculate_iou(best['bbox'], d['bbox']) < overlap_threshold
            ]

        return keep

    def _calculate_iou(self, bbox1, bbox2):
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.

        Args:
            bbox1: (x, y, w, h)
            bbox2: (x, y, w, h)

        Returns:
            IoU value (0.0 to 1.0)
        """
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        # Calculate intersection area
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)

        # Calculate union area
        bbox1_area = w1 * h1
        bbox2_area = w2 * h2
        union_area = bbox1_area + bbox2_area - intersection_area

        return intersection_area / union_area if union_area > 0 else 0.0


def detect_dynamics_ocr(binary_image, staff_info=None):
    """
    Detect dynamics markings using OCR.
    Useful for detecting markings like (p), (f), mf, mp, etc.

    Args:
        binary_image: Binary preprocessed image
        staff_info: Optional staff detection info to limit search region

    Returns:
        List of detected dynamics symbols with positions
    """
    if not PYTESSERACT_AVAILABLE:
        return []

    detections = []

    # Invert for OCR (black text on white background)
    inverted = cv2.bitwise_not(binary_image)

    # Get staff regions to search below each staff
    if staff_info and staff_info.get('staff_groups'):
        search_regions = _get_dynamics_search_regions(binary_image, staff_info)
    else:
        # Search entire image
        search_regions = [(0, 0, binary_image.shape[1], binary_image.shape[0])]

    dynamics_pattern = re.compile(
        r'\b(pp?p?|ff?f?|mf|mp|sf|sfz?|fp|rf?z?)\b|\([pf]+\)',
        re.IGNORECASE
    )

    for region_idx, (x, y, w, h) in enumerate(search_regions):
        # Extract region
        region = inverted[y:y+h, x:x+w]

        try:
            # Run OCR on region
            ocr_data = pytesseract.image_to_data(
                region,
                output_type=pytesseract.Output.DICT,
                config='--psm 6'
            )

            # Look for dynamics markings in OCR results
            for i, text in enumerate(ocr_data['text']):
                if not text.strip():
                    continue

                # Check if this looks like a dynamics marking
                match = dynamics_pattern.search(text.lower())
                if match:
                    # Extract the dynamics symbol
                    symbol = match.group(0)
                    # Remove parentheses if present
                    symbol = symbol.replace('(', '').replace(')', '')

                    conf = ocr_data['conf'][i]
                    if conf > 30:  # Minimum confidence threshold
                        left = ocr_data['left'][i]
                        top = ocr_data['top'][i]
                        width = ocr_data['width'][i]
                        height = ocr_data['height'][i]

                        detections.append({
                            'symbol': symbol,
                            'position': (x + left, y + top),
                            'confidence': conf / 100.0,
                            'bbox': (x + left, y + top, width, height),
                            'method': 'ocr'
                        })

        except Exception as e:
            # OCR failed for this region, continue
            continue

    return detections


def _get_dynamics_search_regions(binary_image, staff_info):
    """
    Get regions where dynamics markings typically appear (below staves).

    Args:
        binary_image: Binary image
        staff_info: Staff detection results

    Returns:
        List of (x, y, w, h) regions
    """
    height, width = binary_image.shape[:2]
    regions = []

    staff_groups = staff_info.get('staff_groups', [])

    for staff in staff_groups:
        # Dynamics appear below the staff
        bottom_line = staff[-1]  # Last (bottom) line of staff

        # Search region: below staff to halfway to next staff (or image bottom)
        y_start = bottom_line + 5
        y_end = min(bottom_line + 100, height)  # Search ~100 pixels below

        regions.append((0, y_start, width, y_end - y_start))

    return regions


def detect_dynamics_simple(binary_image, templates_dir=None, threshold=0.7, staff_info=None):
    """
    Simple function interface for dynamics detection.
    Uses both template matching and OCR for robust detection.

    Args:
        binary_image: Binary preprocessed image
        templates_dir: Optional templates directory
        threshold: Matching threshold for template matching
        staff_info: Optional staff info for OCR-based detection

    Returns:
        List of detected dynamics symbols
    """
    detections = []

    # Try template matching first
    try:
        detector = DynamicsDetector(templates_dir)
        template_detections = detector.detect_dynamics(binary_image, threshold)
        detections.extend(template_detections)
    except Exception:
        pass

    # Also try OCR-based detection (catches markings templates might miss)
    try:
        ocr_detections = detect_dynamics_ocr(binary_image, staff_info)
        # Merge detections, avoiding duplicates
        detections = _merge_detections(detections, ocr_detections)
    except Exception:
        pass

    return detections


def _merge_detections(detections1, detections2, distance_threshold=30):
    """
    Merge two lists of detections, removing duplicates.

    Args:
        detections1: First list of detections
        detections2: Second list of detections
        distance_threshold: Maximum distance to consider as duplicate

    Returns:
        Merged list of detections
    """
    if not detections1:
        return detections2
    if not detections2:
        return detections1

    merged = list(detections1)

    for det2 in detections2:
        pos2 = det2['position']
        is_duplicate = False

        for det1 in merged:
            pos1 = det1['position']
            distance = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

            if distance < distance_threshold:
                # Same detection, keep the one with higher confidence
                if det2['confidence'] > det1['confidence']:
                    merged.remove(det1)
                    merged.append(det2)
                is_duplicate = True
                break

        if not is_duplicate:
            merged.append(det2)

    return merged


def create_dynamics_summary(detections):
    """
    Create a summary of detected dynamics symbols.

    Args:
        detections: List of detection dictionaries

    Returns:
        List of symbol names in order of appearance
    """
    return [d['symbol'] for d in detections]


# TODO: Future enhancements
# - Add support for crescendo/diminuendo detection (hairpins)
# - Implement context-aware filtering (dynamics typically appear below staff)
# - Add temporal ordering based on musical flow
# - Support for articulation marks (staccato, accent, etc.)
