import platform
import time

import numpy as np
import onnxruntime as ort

print(f"OS: {platform.system()} | Architecture: {platform.machine()}")
assert platform.machine() == "aarch64", f"Expected aarch64, got {platform.machine()}"

dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)

for model_path in ["models/best.onnx", "models/best_int8.onnx"]:
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    
    start = time.perf_counter()
    outputs = session.run(None, {input_name: dummy_input})
    ms = (time.perf_counter() - start) * 1000
    
    print(f"[OK] {model_path} -> output shape: {outputs[0].shape} | latency: {ms:.1f} ms")
