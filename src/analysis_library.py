"""Compatibility entry point. Implementation lives in ergolift.application.analysis_library."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.application.analysis_library", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.application.analysis_library")
