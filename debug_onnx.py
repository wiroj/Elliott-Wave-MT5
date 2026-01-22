import sys
print(f"Python: {sys.version}")
try:
    import onnx
    print("onnx imported")
    import onnxruntime
    print("onnxruntime imported")
    from skl2onnx import to_onnx
    print("skl2onnx imported")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Error: {e}")
