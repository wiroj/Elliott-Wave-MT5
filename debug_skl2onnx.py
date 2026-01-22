try:
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType
    print("skl2onnx imported successfully")
except Exception as e:
    print(f"skl2onnx Error: {e}")
