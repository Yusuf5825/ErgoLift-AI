"""Use the canonical module to preserve historical fingerprints and class identity."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("action_verifier_v61")
