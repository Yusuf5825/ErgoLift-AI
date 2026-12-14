"""Compatibility entry point. Implementation lives in ergolift.evaluation.data_quality_audit."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.evaluation.data_quality_audit", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.evaluation.data_quality_audit")
