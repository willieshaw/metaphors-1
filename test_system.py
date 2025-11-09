#!/usr/bin/env python3
"""
Automated test script for Lite OMR system.
Runs a series of tests to verify all components work correctly.
"""

import sys
import os
import json

# Colors for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_header(text):
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'=' * 60}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'=' * 60}{Colors.END}\n")

def print_success(text):
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")

def print_error(text):
    print(f"{Colors.RED}✗ {text}{Colors.END}")

def print_warning(text):
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")

def print_info(text):
    print(f"  {text}")


def test_imports():
    """Test that all required modules can be imported."""
    print_header("Test 1: Checking Dependencies")

    modules = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('pytesseract', 'pytesseract')
    ]

    all_good = True
    for module_name, package_name in modules:
        try:
            __import__(module_name)
            print_success(f"{package_name} is installed")
        except ImportError:
            print_error(f"{package_name} is NOT installed")
            print_info(f"Install with: pip install {package_name}")
            all_good = False

    return all_good


def test_lite_omr_imports():
    """Test that lite_omr modules can be imported."""
    print_header("Test 2: Checking Lite OMR Modules")

    modules = [
        'lite_omr.preprocess',
        'lite_omr.staff_detection',
        'lite_omr.texture',
        'lite_omr.dynamics',
        'lite_omr.utils'
    ]

    all_good = True
    for module_name in modules:
        try:
            __import__(module_name)
            print_success(f"{module_name} imports successfully")
        except Exception as e:
            print_error(f"{module_name} failed to import: {e}")
            all_good = False

    return all_good


def test_template_generation():
    """Test template generation."""
    print_header("Test 3: Generating Dynamics Templates")

    try:
        from lite_omr.utils import create_template_images

        templates_dir = 'lite_omr/templates'
        create_template_images(templates_dir, font_size=40)

        # Check that templates were created
        expected_templates = ['f', 'ff', 'fff', 'p', 'pp', 'ppp', 'mf', 'mp', 'sf', 'fp']
        templates_found = 0

        for template in expected_templates:
            template_path = os.path.join(templates_dir, f'{template}.png')
            if os.path.exists(template_path):
                templates_found += 1

        print_success(f"Generated {templates_found}/{len(expected_templates)} templates")

        return templates_found > 0

    except Exception as e:
        print_error(f"Template generation failed: {e}")
        return False


def create_test_image():
    """Create a simple test image with staff lines."""
    print_header("Test 4: Creating Test Image")

    try:
        import cv2
        import numpy as np

        # Create test directory
        os.makedirs('test_images', exist_ok=True)

        # Create blank white image
        img = np.ones((600, 800, 3), dtype=np.uint8) * 255

        # Draw 5 staff lines (simulate a musical staff)
        staff_spacing = 15
        start_y = 200
        for i in range(5):
            y = start_y + (i * staff_spacing)
            cv2.line(img, (50, y), (750, y), (0, 0, 0), 2)

        # Add some random "notes" (circles)
        np.random.seed(42)
        for x in [100, 200, 300, 400, 500]:
            y = start_y + (2 * staff_spacing) + np.random.randint(-20, 20)
            cv2.circle(img, (x, y), 6, (0, 0, 0), -1)

        # Add a second staff
        start_y2 = 400
        for i in range(5):
            y = start_y2 + (i * staff_spacing)
            cv2.line(img, (50, y), (750, y), (0, 0, 0), 2)

        # Save the test image
        test_path = 'test_images/simple_test.jpg'
        cv2.imwrite(test_path, img)

        print_success(f"Created test image: {test_path}")
        return test_path

    except Exception as e:
        print_error(f"Failed to create test image: {e}")
        return None


def test_preprocessing(test_image):
    """Test preprocessing module."""
    print_header("Test 5: Testing Preprocessing")

    try:
        from lite_omr.preprocess import preprocess_image

        result = preprocess_image(test_image)

        assert 'original' in result, "Missing 'original' key"
        assert 'gray' in result, "Missing 'gray' key"
        assert 'binary' in result, "Missing 'binary' key"
        assert 'deskewed' in result, "Missing 'deskewed' key"

        print_success("Preprocessing successful")
        print_info(f"Original shape: {result['original'].shape}")
        print_info(f"Binary shape: {result['binary'].shape}")

        return result

    except Exception as e:
        print_error(f"Preprocessing failed: {e}")
        return None


def test_staff_detection(preprocessed):
    """Test staff detection module."""
    print_header("Test 6: Testing Staff Detection")

    try:
        from lite_omr.staff_detection import detect_staff_lines

        staff_info = detect_staff_lines(preprocessed['deskewed'])

        print_success("Staff detection successful")
        print_info(f"Staff lines detected: {len(staff_info['staff_lines'])}")
        print_info(f"Complete staves: {len(staff_info['staff_groups'])}")
        print_info(f"Staff spacing: {staff_info['staff_spacing']:.2f} pixels")

        if len(staff_info['staff_lines']) < 5:
            print_warning("Expected at least 5 staff lines")

        return staff_info

    except Exception as e:
        print_error(f"Staff detection failed: {e}")
        return None


def test_texture_classification(preprocessed, staff_info):
    """Test texture classification module."""
    print_header("Test 7: Testing Texture Classification")

    try:
        from lite_omr.texture import classify_texture

        texture_info = classify_texture(preprocessed['deskewed'], staff_info)

        print_success("Texture classification successful")
        print_info(f"Density class: {texture_info['density_class']}")
        print_info(f"Black pixel ratio: {texture_info['black_pixel_ratio']:.4f}")
        print_info(f"Complexity score: {texture_info['complexity_score']:.2f}")

        assert texture_info['density_class'] in ['sparse', 'medium', 'dense'], \
            f"Invalid density class: {texture_info['density_class']}"

        return texture_info

    except Exception as e:
        print_error(f"Texture classification failed: {e}")
        return None


def test_dynamics_detection(preprocessed):
    """Test dynamics detection module."""
    print_header("Test 8: Testing Dynamics Detection")

    try:
        from lite_omr.dynamics import detect_dynamics_simple

        detections = detect_dynamics_simple(preprocessed['deskewed'], threshold=0.7)

        print_success("Dynamics detection successful")
        print_info(f"Detections found: {len(detections)}")

        if len(detections) == 0:
            print_warning("No dynamics detected (expected for simple test image)")
        else:
            for det in detections[:5]:  # Show first 5
                print_info(f"  - {det['symbol']} at {det['position']} (conf: {det['confidence']:.3f})")

        return detections

    except Exception as e:
        print_error(f"Dynamics detection failed: {e}")
        return None


def test_full_pipeline(test_image):
    """Test the full CLI pipeline."""
    print_header("Test 9: Testing Full CLI Pipeline")

    try:
        import subprocess

        output_json = 'test_images/test_results.json'
        output_viz = 'test_images/test_visualization.png'

        cmd = [
            'python3', 'run.py',
            '--image', test_image,
            '--out', output_json,
            '--visualize', output_viz
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            print_success("CLI executed successfully")

            # Check output files
            if os.path.exists(output_json):
                print_success(f"Output JSON created: {output_json}")

                with open(output_json) as f:
                    data = json.load(f)

                # Verify required keys
                required_keys = ['staff_info', 'texture', 'dynamics', 'tempo', 'metadata']
                for key in required_keys:
                    if key in data:
                        print_success(f"  - Key '{key}' present")
                    else:
                        print_error(f"  - Key '{key}' missing")
            else:
                print_error("Output JSON not created")

            if os.path.exists(output_viz):
                print_success(f"Visualization created: {output_viz}")
            else:
                print_warning("Visualization not created")

            return True
        else:
            print_error(f"CLI failed with return code {result.returncode}")
            print_info("STDOUT:")
            print(result.stdout)
            print_info("STDERR:")
            print(result.stderr)
            return False

    except Exception as e:
        print_error(f"Full pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print_header("Lite OMR System Test Suite")
    print("This script will test all components of the Lite OMR system.\n")

    tests_passed = 0
    tests_failed = 0

    # Test 1: Dependencies
    if test_imports():
        tests_passed += 1
    else:
        tests_failed += 1
        print_error("\nCannot continue without dependencies. Please install:")
        print_info("pip install -r requirements.txt")
        return 1

    # Test 2: Lite OMR modules
    if test_lite_omr_imports():
        tests_passed += 1
    else:
        tests_failed += 1
        print_error("\nLite OMR modules failed to import. Check for syntax errors.")
        return 1

    # Test 3: Template generation
    if test_template_generation():
        tests_passed += 1
    else:
        tests_failed += 1

    # Test 4: Create test image
    test_image = create_test_image()
    if test_image:
        tests_passed += 1
    else:
        tests_failed += 1
        print_error("\nCannot continue without test image.")
        return 1

    # Test 5: Preprocessing
    preprocessed = test_preprocessing(test_image)
    if preprocessed:
        tests_passed += 1
    else:
        tests_failed += 1
        print_error("\nCannot continue without preprocessing.")
        return 1

    # Test 6: Staff detection
    staff_info = test_staff_detection(preprocessed)
    if staff_info:
        tests_passed += 1
    else:
        tests_failed += 1

    # Test 7: Texture classification
    texture_info = test_texture_classification(preprocessed, staff_info)
    if texture_info:
        tests_passed += 1
    else:
        tests_failed += 1

    # Test 8: Dynamics detection
    detections = test_dynamics_detection(preprocessed)
    if detections is not None:
        tests_passed += 1
    else:
        tests_failed += 1

    # Test 9: Full pipeline
    if test_full_pipeline(test_image):
        tests_passed += 1
    else:
        tests_failed += 1

    # Final summary
    print_header("Test Summary")
    total_tests = tests_passed + tests_failed
    print(f"Total tests: {total_tests}")
    print_success(f"Passed: {tests_passed}")
    if tests_failed > 0:
        print_error(f"Failed: {tests_failed}")
    else:
        print_success("All tests passed!")

    print("\n" + "=" * 60)
    if tests_failed == 0:
        print_success("✓ LITE OMR SYSTEM IS WORKING CORRECTLY")
        print("\nYou can now test with real sheet music:")
        print_info("python run.py --image your_music.jpg --out results.json")
    else:
        print_error("✗ SOME TESTS FAILED")
        print("\nPlease check the errors above and fix them.")
        print("See TESTING.md for troubleshooting help.")

    print("=" * 60 + "\n")

    return 0 if tests_failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
