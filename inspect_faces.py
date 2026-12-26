import argparse
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Снимки лиц для выбора персонажа")
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--out", type=Path, default=Path("faces"))
parser.add_argument("--interval", type=float, default=10)
parser.add_argument("--max-samples", type=int, default=80)
args = parser.parse_args()
if args.interval <= 0 or args.max_samples < 1:
    parser.error("Интервал и число проб должны быть положительными")
args.out.mkdir(parents=True, exist_ok=True)
det = cv2.FaceDetectorYN.create(
    "onnx", np.frombuffer((root / "models/face_detection_yunet_2023mar.onnx").read_bytes(),
                          np.uint8), np.empty(0, np.uint8), (320, 320), .75, .3, 5000)
cap = cv2.VideoCapture(str(args.input))
if not cap.isOpened():
    raise ValueError("Не удалось открыть видео")
fps = cap.get(cv2.CAP_PROP_FPS)
frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
if fps <= 0:
    raise ValueError("Не удалось определить FPS")
tiles = []
for t in np.arange(0, frames / fps, args.interval)[:args.max_samples]:
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t * 1000))
    ok, frame = cap.read()
    if not ok:
        continue
    h, w = frame.shape[:2]
    scale = min(1.0, 960 / w)
    sample = cv2.resize(frame, (round(w*scale), round(h*scale)))
    det.setInputSize((sample.shape[1], sample.shape[0]))
    _, faces = det.detect(sample)
    if faces is None:
        continue
    for face in sorted(faces, key=lambda f: f[2]*f[3], reverse=True):
        x, y, fw, fh = face[:4] / scale
        x0, y0 = max(0, int(x-.3*fw)), max(0, int(y-.3*fh))
        x1, y1 = min(w, int(x+1.3*fw)), min(h, int(y+1.3*fh))
        crop = frame[y0:y1, x0:x1]
        if not crop.size:
            continue
        name = f"face_{len(tiles):04d}.jpg"
        ok, data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            (args.out / name).write_bytes(data.tobytes())
        tile = np.zeros((190, 160, 3), np.uint8)
        ratio = min(160/crop.shape[1], 160/crop.shape[0])
        thumb = cv2.resize(crop, (max(1, round(crop.shape[1]*ratio)),
                                  max(1, round(crop.shape[0]*ratio))))
        th, tw = thumb.shape[:2]
        tile[:th, (160-tw)//2:(160-tw)//2+tw] = thumb
        cv2.putText(tile, f"{len(tiles):04d}  {int(t)//60:02d}:{int(t)%60:02d}",
                    (5, 180), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        tiles.append(tile)
cap.release()
for page in range(0, len(tiles), 100):
    group = tiles[page:page+100]
    while len(group) % 5:
        group.append(np.zeros((190, 160, 3), np.uint8))
    sheet = np.vstack([np.hstack(group[i:i+5]) for i in range(0, len(group), 5)])
    _, data = cv2.imencode(".jpg", sheet)
    (args.out / f"sheet_{page//100:02d}.jpg").write_bytes(data.tobytes())
print(f"Найдено снимков лиц: {len(tiles)}. Папка: {args.out}")
