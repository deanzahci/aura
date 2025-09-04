#!/usr/bin/env python3
"""
Comprehensive test runner for all model tests in the aura project.
Tests both P300 and MI models with multiprocessing support.
"""

import sys
import subprocess
from pathlib import Path
import time

def run_test(test_path: str, description: str):
    """Run a single test and report results."""
    # print(f"\n{'=' * 60}")
    # print(f"🧪 Running: {description}")
    # print(f"📁 File: {test_path}")
    # print('=' * 60)
    
    try:
        start_time = time.time()
        # Change to parent directory to run tests
        parent_dir = Path(__file__).parent.parent
        result = subprocess.run([
            'uv', 'run', 'python', f'tests/{test_path}'
        ], cwd=parent_dir, capture_output=False, check=True)
        
        duration = time.time() - start_time
        # print(f"\n✅ TEST PASSED ({duration:.1f}s)")
        return True
        
    except subprocess.CalledProcessError as e:
        # print(f"\n❌ TEST FAILED (Exit code: {e.returncode})")
        return False
    except Exception as e:
        # print(f"\n💥 TEST ERROR: {e}")
        return False

def main():
    """Run all tests in the project."""
    # print("🧪 AURA Project Test Suite")
    # print("=" * 60)
    # print("📖 For detailed test documentation, see: models/README.md")
    # print()
    
    tests = [
        ("models/test_p300_model.py", "P300 Model Unit Tests"),
        ("models/test_p300_integration.py", "P300 Integration Tests"),
        ("models/test_mi_model.py", "MI Model Unit Tests"),
        ("models/test_mi_integration.py", "MI Model Integration Tests"),
    ]
    
    passed = 0
    total = len(tests)
    start_time = time.time()
    
    for test_path, description in tests:
        if run_test(test_path, description):
            passed += 1
        time.sleep(1)  # Brief pause between tests
    
    # Final summary
    total_time = time.time() - start_time
    # print(f"\n{'=' * 60}")
    # print(f"📊 FINAL TEST SUMMARY")
    # print(f"{'=' * 60}")
    # print(f"⏱️  Total time: {total_time:.1f}s")
    # print(f"✅ Passed: {passed}/{total}")
    # print(f"❌ Failed: {total - passed}/{total}")
    
    if passed == total:
        # print("🎉 ALL TESTS PASSED! Both P300 and MI models are ready for multiprocessing.")
    else:
        # print("⚠️  Some tests failed. Check the output above for details.")
        
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
