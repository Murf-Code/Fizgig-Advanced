"""Compatibility import for the canonical trainer-package research implementation."""
from fizgig.training.adam_bounded_optimizer import (
    BoundedOptimizer, DEFAULTS, eligible, make_optimizer, validate_config,
)
