"""Create a hand-drawn head outline for the included reference photograph."""
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parent
image = cv2.imdecode(np.frombuffer((root / "snape_reference.jpg").read_bytes(),
                                   np.uint8), cv2.IMREAD_COLOR)
if image is None or image.shape[:2] != (576, 1024):
    raise ValueError("Unexpected reference image dimensions")
points = np.array([(478, 0), (546, 0), (584, 18), (621, 51), (643, 90),
                   (658, 156), (656, 235), (642, 296), (616, 323),
                   (589, 307), (560, 286), (502, 288), (467, 314),
                   (430, 307), (406, 263), (398, 200), (401, 132),
                   (418, 70), (448, 21)], dtype=np.int32)
mask = np.zeros(image.shape[:2], np.uint8)
cv2.fillPoly(mask, [points], 255)
mask = cv2.GaussianBlur(mask, (9, 9), 0)
ok, data = cv2.imencode(".png", mask)
if not ok:
    raise RuntimeError("Could not encode mask")
(root / "snape_head_mask.png").write_bytes(data.tobytes())
