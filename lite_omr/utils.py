"""
Utility functions for the Lite OMR system.
"""

import cv2
import numpy as np
import os


def create_template_images(output_dir, font_size=40):
    """
    Create simple template images for dynamics symbols.
    Uses OpenCV to render italic text for f, p, mf, etc.

    Args:
        output_dir: Directory to save template images
        font_size: Base font size for templates
    """
    os.makedirs(output_dir, exist_ok=True)

    # Define dynamics symbols to create
    symbols = {
        'f': 'f',
        'ff': 'ff',
        'fff': 'fff',
        'p': 'p',
        'pp': 'pp',
        'ppp': 'ppp',
        'mf': 'mf',
        'mp': 'mp',
        'sf': 'sf',
        'fp': 'fp'
    }

    # Use italic font for music dynamics
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = font_size / 30.0  # Normalize to reasonable size
    thickness = max(2, int(font_size / 15))

    for symbol_name, text in symbols.items():
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        # Create white background image with padding
        padding = 10
        img_height = text_height + baseline + 2 * padding
        img_width = text_width + 2 * padding
        img = np.ones((img_height, img_width), dtype=np.uint8) * 255

        # Draw text in black
        text_x = padding
        text_y = text_height + padding
        cv2.putText(
            img, text, (text_x, text_y),
            font, font_scale, 0, thickness, cv2.LINE_AA
        )

        # Save template
        output_path = os.path.join(output_dir, f'{symbol_name}.png')
        cv2.imwrite(output_path, img)
        print(f"Created template: {output_path}")


def visualize_detections(image, detections, output_path=None):
    """
    Visualize detected dynamics symbols on the image.

    Args:
        image: Input image (can be grayscale or color)
        detections: List of detection dictionaries
        output_path: Optional path to save visualization

    Returns:
        Annotated image
    """
    # Convert to color if grayscale
    if len(image.shape) == 2:
        vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis_image = image.copy()

    for detection in detections:
        x, y, w, h = detection['bbox']
        symbol = detection['symbol']
        confidence = detection['confidence']

        # Draw bounding box
        cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Draw label
        label = f"{symbol} ({confidence:.2f})"
        label_y = max(y - 10, 20)
        cv2.putText(
            vis_image, label, (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
        )

    if output_path:
        cv2.imwrite(output_path, vis_image)

    return vis_image


def draw_staff_lines(image, staff_info, output_path=None):
    """
    Visualize detected staff lines on the image.

    Args:
        image: Input image
        staff_info: Staff detection information
        output_path: Optional path to save visualization

    Returns:
        Annotated image
    """
    # Convert to color if grayscale
    if len(image.shape) == 2:
        vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis_image = image.copy()

    staff_lines = staff_info.get('staff_lines', [])
    staff_groups = staff_info.get('staff_groups', [])

    # Draw individual staff lines
    for y in staff_lines:
        cv2.line(vis_image, (0, y), (vis_image.shape[1], y), (255, 0, 0), 1)

    # Draw staff group boundaries
    colors = [(0, 255, 255), (255, 0, 255), (255, 255, 0)]
    for idx, group in enumerate(staff_groups):
        color = colors[idx % len(colors)]
        y_start = group[0]
        y_end = group[-1]

        # Draw horizontal lines at top and bottom of staff
        cv2.line(vis_image, (0, y_start), (vis_image.shape[1], y_start), color, 2)
        cv2.line(vis_image, (0, y_end), (vis_image.shape[1], y_end), color, 2)

    if output_path:
        cv2.imwrite(output_path, vis_image)

    return vis_image


def save_results_json(results, output_path):
    """
    Save OMR results to JSON file.

    Args:
        results: Results dictionary
        output_path: Path to output JSON file
    """
    import json

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {output_path}")


def load_image_safe(image_path):
    """
    Safely load an image with error handling.

    Args:
        image_path: Path to image file

    Returns:
        Loaded image or None

    Raises:
        ValueError: If image cannot be loaded
    """
    if not os.path.exists(image_path):
        raise ValueError(f"Image file not found: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    return img
