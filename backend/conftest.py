"""Pytest bootstrap: ensure the repository root is importable as ``src``.

Lets ``pytest`` be run from any working directory without installing the
package.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
