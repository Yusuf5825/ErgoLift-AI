"""Compatibility entry point. Implementation lives in ergolift.evaluation.inspect_attention."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.evaluation.inspect_attention", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.evaluation.inspect_attention")
