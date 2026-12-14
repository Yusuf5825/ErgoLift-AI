"""Compatibility entry point. Implementation lives in ergolift.training.multi_seed_experiment."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.training.multi_seed_experiment", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.training.multi_seed_experiment")
