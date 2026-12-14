"""Compatibility entry point. Implementation lives in ergolift.research.optimize_action_detector."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.research.optimize_action_detector", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.research.optimize_action_detector")
