"""app package root - intentionally minimal.

This module configures a simple logging -> stdout handler so that when the
`app` package is imported (for example via `python -m app.main`), library
logging messages are printed to the console. Tests and headless runs still
work because this only sets a default handler when no handlers exist.

Keep main.py, arm.py, ml_manager.py, config.py and README.md at the root.
Other implementation modules live in subpackages (models_runtime, eeg_acquition, models).
"""

import logging
import sys

# If the application hasn't configured logging yet, set a default simple
# configuration that writes INFO+ messages to stdout. This makes logs visible
# even in environments that don't configure # logging.
if not # logging.getLogger().handlers:
	handler = # logging.StreamHandler(stream=sys.stdout)
	formatter = # logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
	handler.setFormatter(formatter)
	root = # logging.getLogger()
	root.addHandler(handler)
	root.setLevel(# logging.INFO)

__all__ = []
