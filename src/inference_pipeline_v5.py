"""Compatibility entry point. Implementation lives in ergolift.inference.inference_pipeline_v5."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.inference.inference_pipeline_v5", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.inference.inference_pipeline_v5")
