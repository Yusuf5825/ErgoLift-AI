"""Compatibility entry point. Implementation lives in ergolift.reporting.benchmark_report."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.reporting.benchmark_report", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.reporting.benchmark_report")
