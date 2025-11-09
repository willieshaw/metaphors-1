"""
Dynamics symbol detection module using multi-scale template matching.
Detects dynamics markings like f, ff, p, pp, mf, mp, etc.
"""

import cv2
import numpy as np
import os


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


def detect_dynamics_simple(binary_image, templates_dir=None, threshold=0.7):
    """
    Simple function interface for dynamics detection.

    Args:
        binary_image: Binary preprocessed image
        templates_dir: Optional templates directory
        threshold: Matching threshold

    Returns:
        List of detected dynamics symbols
    """
    detector = DynamicsDetector(templates_dir)
    detections = detector.detect_dynamics(binary_image, threshold)

    return detections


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
