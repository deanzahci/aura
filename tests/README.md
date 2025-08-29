# AURA Test Suite

This directory contains all tests for the AURA (Agentic Unified Robotics Architecture) project.

## Test Organization

```
tests/
├── run_tests.py              # Main test runner for all test suites
├── models/                   # Tests for model classes (P300, MI, etc.)
│   ├── README.md            # Detailed model testing documentation
│   ├── test_p300_model.py   # P300 model unit tests
│   ├── test_p300_integration.py # P300 integration tests
│   ├── test_mi_model.py     # MI model unit tests
│   └── test_mi_integration.py # MI integration tests
└── (future test categories)
    ├── gui/                 # Tkinter GUI tests
    ├── robot_arm/          # Robot arm integration tests
    └── integration/        # End-to-end system tests
```

## Running Tests

### Quick Start
```bash
# Run all tests with the comprehensive test runner
uv run python tests/run_tests.py

# Run specific test category
uv run python tests/models/test_p300_model.py
uv run python tests/models/test_mi_model.py
```

### Test Categories

| Directory | Purpose | Status |
|-----------|---------|---------|
| `models/` | Model classes (P300, MI) | ✅ Active |
| `gui/` | Tkinter interface tests | 🚧 Future |
| `robot_arm/` | Hardware integration | 🚧 Future |
| `integration/` | End-to-end workflows | 🚧 Future |

## Test Requirements

- **Python 3.13+**: Modern Python version
- **UV package manager**: For dependency management
- **Core dependencies**: numpy, scipy, scikit-learn, joblib

## Adding New Tests

1. Create test files following `test_*.py` naming convention
2. Organize by category (models, gui, integration, etc.)
3. Update `run_tests.py` to include new test files
4. Document test purpose and usage in category README

## Test Philosophy

- **Isolated**: Each test runs independently
- **Realistic**: Use real-world scenarios and data patterns  
- **Fast**: Quick execution for development workflow
- **Comprehensive**: Cover happy path, edge cases, and error conditions
