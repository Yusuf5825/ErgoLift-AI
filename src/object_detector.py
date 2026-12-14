"""Compatibility entry point. Implementation lives in ergolift.detection.object_detector."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.detection.object_detector", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.detection.object_detector")
