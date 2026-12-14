import cv2
import time

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Kamera bulunamadi")

# Kamera formatı
settings = [
    ("FOURCC", cv2.CAP_PROP_FOURCC,
     cv2.VideoWriter_fourcc(*"YUY2")),

    ("Width", cv2.CAP_PROP_FRAME_WIDTH, 1920),

    ("Height", cv2.CAP_PROP_FRAME_HEIGHT, 1080),

    ("FPS", cv2.CAP_PROP_FPS, 30)
]

for name, prop, value in settings:
    success = cap.set(prop, value)
    print(f"{name} accepted: {success}")

# Kameranın stabil hale gelmesi
for _ in range(60):
    cap.read()

fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))

print("\n--- Camera Settings ---")
print("Backend:", cap.getBackendName())
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("FPS:", cap.get(cv2.CAP_PROP_FPS))
print("Exposure:", cap.get(cv2.CAP_PROP_EXPOSURE))
print("Autofocus:", cap.get(cv2.CAP_PROP_AUTOFOCUS))

print(
    "Format:",
    "".join(chr((fourcc >> (8*i)) & 255)
            for i in range(4))
)

print("\nBenchmark baslatildi...")

start = time.perf_counter()
frames = 0

while time.perf_counter() - start < 10:

    ret, frame = cap.read()

    if not ret:
        print("Frame read failed")
        break

    frames += 1

elapsed = time.perf_counter() - start

print("\n--- Benchmark Result ---")
print("Frames:", frames)
print("Actual FPS:", round(frames / elapsed, 2))

cap.release()