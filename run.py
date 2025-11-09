#!/usr/bin/env python3
"""
Lite OMR - Main CLI script for sheet music feature extraction.

Usage:
    python run.py --image path/to/sheet_music.jpg --out output.json

Features extracted:
    - Staff geometry (line positions, spacing)
    - Texture/density classification (sparse/medium/dense)
    - Dynamics symbols (f, ff, p, pp, etc.)
"""

import argparse
import json
import os
import sys

# Add lite_omr to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lite_omr.preprocess import preprocess_image
from lite_omr.staff_detection import detect_staff_lines
from lite_omr.texture import classify_texture
from lite_omr.dynamics import detect_dynamics_simple, create_dynamics_summary
from lite_omr.tempo import detect_tempo_simple


def main():
    """
    Main entry point for Lite OMR CLI.
    """
    parser = argparse.ArgumentParser(
        description='Lite OMR - Extract features from sheet music images'
    )
    parser.add_argument(
        '--image',
        required=True,
        help='Path to input sheet music image'
    )
    parser.add_argument(
        '--out',
        required=True,
        help='Path to output JSON file'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.7,
        help='Dynamics detection threshold (default: 0.7)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode with verbose output'
    )
    parser.add_argument(
        '--visualize',
        help='Optional path to save visualization image'
    )

    args = parser.parse_args()

    # Validate input file
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("Lite OMR - Sheet Music Feature Extraction")
    print("=" * 60)
    print(f"Input image: {args.image}")
    print(f"Output file: {args.out}")
    print()

    # Step 1: Preprocessing
    print("[1/4] Preprocessing image...")
    try:
        preprocessed = preprocess_image(args.image)
        print("  ✓ Grayscale conversion complete")
        print("  ✓ Binarization complete")
        print("  ✓ Deskewing complete")
    except Exception as e:
        print(f"  ✗ Error during preprocessing: {e}", file=sys.stderr)
        sys.exit(1)

    # Step 2: Staff Detection
    print("\n[2/4] Detecting staff lines...")
    try:
        staff_info = detect_staff_lines(preprocessed['deskewed'], debug=args.debug)
        num_staves = len(staff_info['staff_groups'])
        print(f"  ✓ Detected {len(staff_info['staff_lines'])} staff lines")
        print(f"  ✓ Found {num_staves} complete staves")
        if staff_info['staff_spacing'] > 0:
            print(f"  ✓ Average staff spacing: {staff_info['staff_spacing']:.2f} pixels")
    except Exception as e:
        print(f"  ✗ Error during staff detection: {e}", file=sys.stderr)
        staff_info = {'staff_lines': [], 'staff_spacing': 0, 'staff_groups': [], 'staff_height': 0}

    # Step 3: Texture Classification
    print("\n[3/4] Classifying texture/density...")
    try:
        texture_info = classify_texture(preprocessed['deskewed'], staff_info)
        print(f"  ✓ Density class: {texture_info['density_class']}")
        print(f"  ✓ Black pixel ratio: {texture_info['black_pixel_ratio']:.4f}")
        print(f"  ✓ Complexity score: {texture_info['complexity_score']:.2f}")
    except Exception as e:
        print(f"  ✗ Error during texture classification: {e}", file=sys.stderr)
        texture_info = {
            'density_class': 'unknown',
            'black_pixel_ratio': 0,
            'note_density': 0,
            'complexity_score': 0
        }

    # Step 4: Tempo Detection
    print("\n[4/5] Detecting tempo marking...")
    try:
        tempo_marking = detect_tempo_simple(
            preprocessed['deskewed'],
            staff_info=staff_info
        )
        if tempo_marking:
            print(f"  ✓ Detected tempo: {tempo_marking}")
        else:
            print("  ℹ No tempo marking detected")
    except Exception as e:
        print(f"  ✗ Error during tempo detection: {e}", file=sys.stderr)
        tempo_marking = None

    # Step 5: Dynamics Detection
    print("\n[5/5] Detecting dynamics symbols...")
    try:
        detections = detect_dynamics_simple(
            preprocessed['deskewed'],
            threshold=args.threshold,
            staff_info=staff_info
        )
        dynamics_list = create_dynamics_summary(detections)
        print(f"  ✓ Detected {len(detections)} dynamics symbols")
        if dynamics_list:
            print(f"  ✓ Symbols found: {', '.join(dynamics_list)}")
        else:
            print("  ℹ No dynamics symbols detected")
    except Exception as e:
        print(f"  ✗ Error during dynamics detection: {e}", file=sys.stderr)
        detections = []
        dynamics_list = []

    # Compile results
    results = {
        'input_file': os.path.abspath(args.image),
        'staff_info': {
            'num_staff_lines': len(staff_info['staff_lines']),
            'num_staves': len(staff_info['staff_groups']),
            'staff_spacing': float(staff_info['staff_spacing']),
            'staff_height': float(staff_info['staff_height'])
        },
        'texture': {
            'density_class': texture_info['density_class'],
            'black_pixel_ratio': float(texture_info['black_pixel_ratio']),
            'complexity_score': float(texture_info['complexity_score'])
        },
        'dynamics': dynamics_list,
        'tempo': tempo_marking,
        'metadata': {
            'version': '0.1.0',
            'detection_threshold': args.threshold
        }
    }

    # Save results to JSON
    print(f"\n{'=' * 60}")
    print("Saving results...")
    try:
        # Create output directory if needed
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✓ Results saved to: {args.out}")
    except Exception as e:
        print(f"✗ Error saving results: {e}", file=sys.stderr)
        sys.exit(1)

    # Optional visualization
    if args.visualize:
        print("\nGenerating visualization...")
        try:
            from lite_omr.utils import visualize_detections, draw_staff_lines
            import cv2

            # Create visualization with staff lines and detections
            vis_image = draw_staff_lines(preprocessed['deskewed'], staff_info)
            vis_image = visualize_detections(vis_image, detections)

            cv2.imwrite(args.visualize, vis_image)
            print(f"✓ Visualization saved to: {args.visualize}")
        except Exception as e:
            print(f"✗ Error creating visualization: {e}", file=sys.stderr)

    print(f"\n{'=' * 60}")
    print("Feature extraction complete!")
    print(f"{'=' * 60}\n")

    # Print summary
    print("Summary:")
    print(f"  Staves detected: {results['staff_info']['num_staves']}")
    print(f"  Texture density: {results['texture']['density_class']}")
    print(f"  Dynamics found: {len(results['dynamics'])}")
    print()

    return 0


if __name__ == '__main__':
    sys.exit(main())
