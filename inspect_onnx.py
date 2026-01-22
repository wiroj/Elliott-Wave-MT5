import onnx

# Load model
model = onnx.load("XAUUSD_d1.onnx")

print("=== ONNX Model Info ===")
print(f"IR Version: {model.ir_version}")
print(f"Producer: {model.producer_name}")

print("\n=== Inputs ===")
for inp in model.graph.input:
    print(f"Name: {inp.name}")
    print(f"Type: {inp.type}")
    shape = [d.dim_value if d.dim_value else d.dim_param for d in inp.type.tensor_type.shape.dim]
    print(f"Shape: {shape}")
    print()

print("\n=== Outputs ===")
for out in model.graph.output:
    print(f"Name: {out.name}")
    print(f"Type: {out.type}")
    shape = [d.dim_value if d.dim_value else d.dim_param for d in out.type.tensor_type.shape.dim]
    print(f"Shape: {shape}")
    print()
