"""Test suite for the sepsis detection pipeline.

The tests are split by dependency footprint:

- ``test_features.py`` and the data/label tests exercise the clinically
  critical, leakage-sensitive logic (forward-fill cutoff, backward-only
  rolling windows, label horizon) and depend only on numpy/pandas.
- ``test_leakage.py`` additionally asserts the patient-level split guarantee.
  The grouped-split tests use scikit-learn when available and otherwise fall
  back to a dependency-free reference splitter so the core invariant is always
  verified.
"""
