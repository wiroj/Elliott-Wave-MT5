try:
    import MetaTrader5
    print("MetaTrader5 imported")
except ImportError as e:
    print(f"MetaTrader5 failed: {e}")

try:
    import pandas
    print("pandas imported")
except ImportError as e:
    print(f"pandas failed: {e}")

try:
    import sklearn
    print("sklearn imported")
except ImportError as e:
    print(f"sklearn failed: {e}")

try:
    import skl2onnx
    print("skl2onnx imported")
except ImportError as e:
    print(f"skl2onnx failed: {e}")

try:
    import pandas_ta
    print("pandas_ta imported")
except ImportError as e:
    print(f"pandas_ta failed: {e}")
