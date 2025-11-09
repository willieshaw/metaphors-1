"""
Texture and density classification module.
Analyzes note density and texture characteristics of sheet music.
"""

import cv2
import numpy as np


def classify_texture(binary_image, staff_info=None):
    """
    Classify the texture/density of sheet music.

    Args:
        binary_image: Binary preprocessed image
        staff_info: Optional staff detection info to focus on musical content

    Returns:
        dict with keys:
            - 'density_class': One of 'sparse', 'medium', 'dense'
            - 'black_pixel_ratio': Ratio of black pixels to total pixels
            - 'note_density': Estimated notes per staff line
            - 'complexity_score': Overall complexity metric (0-100)
    """
    # Calculate black pixel ratio (notation density)
    black_pixel_ratio = calculate_black_pixel_ratio(binary_image)

    # Estimate note density based on connected components
    note_density = estimate_note_density(binary_image, staff_info)

    # Calculate complexity score
    complexity_score = calculate_complexity_score(binary_image)

    # Classify density based on metrics
    density_class = classify_density(
        black_pixel_ratio,
        note_density,
        complexity_score
    )

    return {
        'density_class': density_class,
        'black_pixel_ratio': round(black_pixel_ratio, 4),
        'note_density': round(note_density, 2),
        'complexity_score': round(complexity_score, 2)
    }


def calculate_black_pixel_ratio(binary_image):
    """
    Calculate the ratio of black pixels to total pixels.

    Args:
        binary_image: Binary image (white background, black notation)

    Returns:
        Ratio (0.0 to 1.0)
    """
    # Count black pixels (notation)
    black_pixels = np.sum(binary_image == 0)
    total_pixels = binary_image.size

    return black_pixels / total_pixels if total_pixels > 0 else 0


def estimate_note_density(binary_image, staff_info=None):
    """
    Estimate the density of notes/symbols in the music.

    Args:
        binary_image: Binary preprocessed image
        staff_info: Optional staff information

    Returns:
        Estimated note density score
    """
    # Invert for connected component analysis
    inverted = cv2.bitwise_not(binary_image)

    # Find connected components (potential notes/symbols)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        inverted, connectivity=8
    )

    # Filter out noise (very small components) and very large components (likely staff lines)
    min_area = 10
    max_area = 5000
    valid_components = 0

    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area < area < max_area:
            valid_components += 1

    # Normalize by image area or staff count
    if staff_info and staff_info.get('staff_groups'):
        # Normalize by number of staff groups
        num_staves = len(staff_info['staff_groups'])
        density = valid_components / num_staves if num_staves > 0 else 0
    else:
        # Normalize by image area (per 1000x1000 pixels)
        image_area = binary_image.shape[0] * binary_image.shape[1]
        density = (valid_components / image_area) * 1_000_000

    return density


def calculate_complexity_score(binary_image):
    """
    Calculate overall complexity score based on edge density and variance.

    Args:
        binary_image: Binary preprocessed image

    Returns:
        Complexity score (0-100)
    """
    # Apply edge detection
    edges = cv2.Canny(binary_image, 50, 150)

    # Calculate edge density
    edge_density = np.sum(edges > 0) / edges.size

    # Calculate local variance (indicates complexity)
    # Use a sliding window approach
    kernel_size = 15
    blurred = cv2.GaussianBlur(binary_image.astype(float), (kernel_size, kernel_size), 0)
    variance = cv2.absdiff(binary_image.astype(float), blurred)
    variance_score = np.mean(variance) / 255.0

    # Combine metrics into complexity score (0-100)
    complexity = (edge_density * 0.6 + variance_score * 0.4) * 100

    return min(complexity, 100)


def classify_density(black_pixel_ratio, note_density, complexity_score):
    """
    Classify density into sparse/medium/dense categories.

    Args:
        black_pixel_ratio: Ratio of black pixels
        note_density: Note density score
        complexity_score: Complexity metric

    Returns:
        'sparse', 'medium', or 'dense'
    """
    # Define thresholds (these can be tuned based on real data)
    # Sparse: Few notes, low complexity
    # Medium: Moderate notes and complexity
    # Dense: Many notes, high complexity

    # Weighted score combining all metrics
    density_score = (
        black_pixel_ratio * 40 +
        min(note_density / 100, 1.0) * 30 +
        complexity_score / 100 * 30
    )

    if density_score < 15:
        return 'sparse'
    elif density_score < 35:
        return 'medium'
    else:
        return 'dense'


def analyze_local_density(binary_image, window_size=100):
    """
    Analyze local density variations across the image.
    Useful for detecting sections with different complexity.

    Args:
        binary_image: Binary preprocessed image
        window_size: Size of sliding window

    Returns:
        2D array of local density values
    """
    # TODO: Implement for future enhancement
    # Could use sliding window to create density heatmap
    # Useful for identifying complex vs simple sections
    pass


def estimate_rhythm_complexity(binary_image, staff_info):
    """
    Estimate rhythmic complexity based on note stem and beam patterns.

    Args:
        binary_image: Binary preprocessed image
        staff_info: Staff detection information

    Returns:
        Rhythm complexity score
    """
    # TODO: Implement for future enhancement
    # Detect beamed notes (indicates faster rhythms)
    # Count stems and their orientations
    # Analyze horizontal line patterns (beams)
    pass
