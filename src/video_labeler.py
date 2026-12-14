"""Compatibility entry point. Implementation lives in ergolift.data_processing.video_labeler."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("ergolift.data_processing.video_labeler", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("ergolift.data_processing.video_labeler")
