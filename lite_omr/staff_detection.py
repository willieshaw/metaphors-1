"""
Staff line detection module using Hough transform and morphology.
Detects horizontal staff lines and calculates staff geometry.
"""

import cv2
import numpy as np
from collections import defaultdict


def detect_staff_lines(binary_image, debug=False):
    """
    Detect staff lines in sheet music using Hough line transform.

    Args:
        binary_image: Binary preprocessed image
        debug: If True, return additional debug info

    Returns:
        dict with keys:
            - 'staff_lines': List of y-coordinates for detected staff lines
            - 'staff_spacing': Average spacing between staff lines
            - 'staff_groups': List of staff line groups (5-line staves)
            - 'staff_height': Average height of a staff group
    """
    # Invert image for processing (white lines on black background)
    inverted = cv2.bitwise_not(binary_image)

    # Use morphological operations to enhance horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    detected_lines = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, horizontal_kernel)

    # Apply Hough Line Transform
    lines = cv2.HoughLinesP(
        detected_lines,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=100,
        maxLineGap=10
    )

    if lines is None or len(lines) == 0:
        return {
            'staff_lines': [],
            'staff_spacing': 0,
            'staff_groups': [],
            'staff_height': 0
        }

    # Extract horizontal lines (filter by angle)
    horizontal_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        # Calculate angle
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        # Keep nearly horizontal lines (within 5 degrees of horizontal)
        if angle < 5 or angle > 175:
            # Use average y-coordinate
            y_avg = (y1 + y2) // 2
            horizontal_lines.append(y_avg)

    if len(horizontal_lines) == 0:
        return {
            'staff_lines': [],
            'staff_spacing': 0,
            'staff_groups': [],
            'staff_height': 0
        }

    # Cluster nearby lines (they likely belong to the same staff line)
    staff_lines = cluster_lines(horizontal_lines, threshold=5)

    # Sort staff lines by y-coordinate
    staff_lines.sort()

    # Calculate staff spacing
    staff_spacing = calculate_staff_spacing(staff_lines)

    # Group staff lines into 5-line staves
    staff_groups = group_staff_lines(staff_lines, staff_spacing)

    # Calculate average staff height
    staff_height = 0
    if staff_groups:
        heights = [group[-1] - group[0] for group in staff_groups]
        staff_height = np.mean(heights) if heights else 0

    result = {
        'staff_lines': staff_lines,
        'staff_spacing': staff_spacing,
        'staff_groups': staff_groups,
        'staff_height': staff_height
    }

    return result


def cluster_lines(lines, threshold=5):
    """
    Cluster nearby line positions into single representative lines.

    Args:
        lines: List of y-coordinates
        threshold: Maximum distance to cluster

    Returns:
        List of clustered line positions
    """
    if not lines:
        return []

    lines_sorted = sorted(lines)
    clustered = []
    current_cluster = [lines_sorted[0]]

    for line in lines_sorted[1:]:
        if line - current_cluster[-1] <= threshold:
            current_cluster.append(line)
        else:
            # Take mean of cluster
            clustered.append(int(np.mean(current_cluster)))
            current_cluster = [line]

    # Add last cluster
    if current_cluster:
        clustered.append(int(np.mean(current_cluster)))

    return clustered


def calculate_staff_spacing(staff_lines):
    """
    Calculate average spacing between staff lines.

    Args:
        staff_lines: Sorted list of staff line y-coordinates

    Returns:
        Average spacing (float)
    """
    if len(staff_lines) < 2:
        return 0

    spacings = []
    for i in range(len(staff_lines) - 1):
        spacing = staff_lines[i + 1] - staff_lines[i]
        # Only consider reasonable spacings (likely same staff)
        if 5 < spacing < 50:  # Typical staff line spacing range
            spacings.append(spacing)

    return np.mean(spacings) if spacings else 0


def group_staff_lines(staff_lines, staff_spacing):
    """
    Group staff lines into 5-line staves.

    Args:
        staff_lines: Sorted list of staff line y-coordinates
        staff_spacing: Average staff line spacing

    Returns:
        List of staff groups, each containing 5 line y-coordinates
    """
    if len(staff_lines) < 5 or staff_spacing == 0:
        return []

    groups = []
    current_group = [staff_lines[0]]

    for i in range(1, len(staff_lines)):
        spacing = staff_lines[i] - staff_lines[i - 1]

        # If spacing is close to expected staff spacing, add to current group
        if abs(spacing - staff_spacing) < staff_spacing * 0.5:
            current_group.append(staff_lines[i])

            # If we have 5 lines, complete this staff group
            if len(current_group) == 5:
                groups.append(current_group[:])
                current_group = []
        else:
            # Gap is too large, start new group
            if len(current_group) >= 3:  # Save partial staff if it has at least 3 lines
                # TODO: Handle incomplete staves
                pass
            current_group = [staff_lines[i]]

    return groups


def get_staff_regions(staff_groups, image_height, margin=20):
    """
    Get bounding regions for each staff.

    Args:
        staff_groups: List of staff line groups
        image_height: Height of the image
        margin: Margin to add above/below staff

    Returns:
        List of (y_start, y_end) tuples for each staff region
    """
    regions = []

    for group in staff_groups:
        y_start = max(0, group[0] - margin)
        y_end = min(image_height, group[-1] + margin)
        regions.append((y_start, y_end))

    return regions
