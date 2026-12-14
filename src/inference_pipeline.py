"""Compatibility entry point. Implementation lives in ergolift.legacy.inference_pipeline."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.legacy.inference_pipeline", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.legacy.inference_pipeline")
