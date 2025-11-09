#!/usr/bin/env python3
"""
Script to generate dynamics template images.
Run this once to create the template images used for dynamics detection.
"""

import os
import sys

# Add lite_omr to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lite_omr.utils import create_template_images


if __name__ == '__main__':
    templates_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'lite_omr', 'templates'
    )

    print(f"Generating dynamics templates in: {templates_dir}")
    create_template_images(templates_dir, font_size=40)
    print("Template generation complete!")
