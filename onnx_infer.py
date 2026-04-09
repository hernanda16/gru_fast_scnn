import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

import time


# ===== LOAD ENGINE =====
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def load_engine(path):
    with open(path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())


engine = load_engine("fast_scnn.engine")
context = engine.create_execution_context()


# ===== BUFFER =====
input_shape = (1, 3, 360, 640)
output_shape = (1, 1, 360, 640)

d_input = cuda.mem_alloc(int(np.prod(input_shape)) * np.float32().nbytes)
d_output = cuda.mem_alloc(int(np.prod(output_shape)) * np.float32().nbytes)

stream = cuda.Stream()


# ===== PREPROCESS =====
def preprocess(frame):
    frame = cv2.resize(frame, (640, 360))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32) / 255.0
    frame = np.transpose(frame, (2, 0, 1))
    frame = np.expand_dims(frame, axis=0)
    frame = np.ascontiguousarray(frame)
    return frame


# ===== POSTPROCESS =====
def postprocess(output):
    mask = output[0, 0]
    mask = (mask > 0.5).astype(np.uint8) * 255
    return mask


# ===== VIDEO IO =====
cap = cv2.VideoCapture("video/3_rgb_output.mp4")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output/output.mp4", fourcc, 30, (640, 360))

last_time = time.time()

# ===== INFERENCE LOOP =====
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    inp = preprocess(frame)

    cuda.memcpy_htod_async(d_input, inp, stream)

    # context.execute_async_v2(
    #     bindings=[int(d_input), int(d_output)],
    #     stream_handle=stream.handle
    # )

    context.set_tensor_address("input", int(d_input))
    context.set_tensor_address("logits", int(d_output))

    context.execute_async_v3(stream_handle=stream.handle)

    output = np.empty(output_shape, dtype=np.float32)
    cuda.memcpy_dtoh_async(output, d_output, stream)

    stream.synchronize()

    mask = postprocess(output)

    # convert mask ke 3 channel biar bisa ditulis video
    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    overlay = cv2.addWeighted(frame, 0.5, mask_vis, 0.5, 0)

    out.write(overlay)

    current_time = time.time()
    fps = 1.0 / (current_time - last_time)
    last_time = current_time
    print(f"FPS: {fps:.2f}")

cap.release()
out.release()
print("Done")