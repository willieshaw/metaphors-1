"""
Image preprocessing module for OMR pipeline.
Handles grayscale conversion, thresholding, and deskewing.
"""

import cv2
import numpy as np


def preprocess_image(image_path):
    """
    Preprocess sheet music image for OMR analysis.

    Args:
        image_path: Path to input image

    Returns:
        dict with keys:
            - 'original': Original image (BGR)
            - 'gray': Grayscale image
            - 'binary': Binary (thresholded) image
            - 'deskewed': Deskewed binary image
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply binary thresholding (Otsu's method)
    binary = apply_threshold(gray)

    # Deskew the image
    deskewed = deskew_image(binary)

    return {
        'original': img,
        'gray': gray,
        'binary': binary,
        'deskewed': deskewed
    }


def apply_threshold(gray_image):
    """
    Apply adaptive thresholding to grayscale image.

    Args:
        gray_image: Grayscale input image

    Returns:
        Binary image (white background, black notation)
    """
    # Invert so that music notation is white on black background
    # Then apply Otsu's thresholding
    _, binary = cv2.threshold(
        gray_image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # For sheet music, we typically want black notation on white background
    # Check if we need to invert
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    return binary


def deskew_image(binary_image):
    """
    Deskew image by detecting staff line angles.

    Args:
        binary_image: Binary input image

    Returns:
        Deskewed binary image
    """
    # Invert for processing (black background, white lines)
    inverted = cv2.bitwise_not(binary_image)

    # Find coordinates of all non-zero pixels
    coords = np.column_stack(np.where(inverted > 0))

    if len(coords) == 0:
        return binary_image

    # Calculate skew angle using minimum area rectangle
    angle = cv2.minAreaRect(coords)[-1]

    # Adjust angle
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Only deskew if angle is significant (> 0.5 degrees)
    if abs(angle) < 0.5:
        return binary_image

    # Rotate image
    (h, w) = binary_image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    deskewed = cv2.warpAffine(
        binary_image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return deskewed


def denoise_image(binary_image, kernel_size=3):
    """
    Remove noise from binary image using morphological operations.

    Args:
        binary_image: Binary input image
        kernel_size: Size of morphological kernel

    Returns:
        Denoised binary image
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    # Apply opening (erosion followed by dilation) to remove small noise
    denoised = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)

    # Apply closing (dilation followed by erosion) to fill small holes
    denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)

    return denoised
