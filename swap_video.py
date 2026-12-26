import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_dll_handles = []
if os.name == "nt" and os.environ.get("SWAP_CUDA_DLL_DIR"):
    dll_dir = os.environ["SWAP_CUDA_DLL_DIR"]
    os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
    _dll_handles.append(os.add_dll_directory(dll_dir))

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
ARCFACE = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                    [56.0252, 71.7366], [41.5493, 92.3655],
                    [70.7299, 92.2041]], dtype=np.float32)


def align(image, landmarks, size):
    if size == 128:
        dst = ARCFACE.copy()
        dst[:, 0] += 8
    else:
        dst = ARCFACE * (size / 112.0)
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32), dst, method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("Не удалось выровнять лицо")
    crop = cv2.warpAffine(image, matrix, (size, size), borderValue=0)
    return crop, matrix


def choose_face(faces, previous=None):
    if len(faces) == 0:
        return None
    if previous is None:
        return max(faces, key=lambda f: f[2] * f[3])
    px, py, pw, ph = previous[:4]
    center = np.array([px + pw / 2, py + ph / 2])
    def distance(face):
        x, y, w, h = face[:4]
        return np.linalg.norm(np.array([x + w / 2, y + h / 2]) - center)
    candidate = min(faces, key=distance)
    return candidate if distance(candidate) < max(pw, ph) * 1.5 else None


class CudaDetector:
    def __init__(self, path, options):
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                             providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("CUDA не загрузилась для детектора")
        self.grids = {}
        for stride in (8, 16, 32):
            yy, xx = np.mgrid[:640//stride, :640//stride]
            centers = np.stack((xx, yy), axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self.grids[stride] = np.repeat(centers, 2, axis=0)

    def detect(self, image):
        h, w = image.shape[:2]
        scale = min(640 / w, 640 / h)
        resized = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))))
        canvas = np.zeros((640, 640, 3), np.uint8)
        canvas[:resized.shape[0], :resized.shape[1]] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1/128.0, (640, 640),
                                    (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        faces = []
        for i, stride in enumerate((8, 16, 32)):
            scores = outputs[i].reshape(-1)
            boxes = outputs[i+3] * stride
            landmarks = outputs[i+6].reshape(-1, 5, 2) * stride
            centers = self.grids[stride]
            for j in np.flatnonzero(scores >= .75):
                c = centers[j]
                x1, y1 = (c - boxes[j, :2]) / scale
                x2, y2 = (c + boxes[j, 2:]) / scale
                if x2 <= x1 or y2 <= y1:
                    continue
                points = (centers[j] + landmarks[j]) / scale
                faces.append(np.array([x1, y1, x2-x1, y2-y1,
                                       *points.reshape(-1), scores[j]], np.float32))
        if not faces:
            return []
        indices = cv2.dnn.NMSBoxes([f[:4].tolist() for f in faces],
                                   [float(f[-1]) for f in faces], .75, .4)
        return [faces[int(i)] for i in np.asarray(indices).reshape(-1)]


class Swapper:
    def __init__(self, reference, cuda=False, targets=None, threshold=0.4, head_mask=None,
                 head_style="animated"):
        det = MODELS / "face_detection_yunet_2023mar.onnx"
        rec = MODELS / "buffalo_l" / "w600k_r50.onnx"
        swap = MODELS / "inswapper_128.onnx"
        for path in (det, rec, swap):
            if not path.is_file():
                raise FileNotFoundError(f"Нет модели {path}. Запустите setup.ps1")
        providers = ["CPUExecutionProvider"]
        if cuda:
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA provider недоступен. См. README.md")
            providers.insert(0, "CUDAExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3
        self.rec = ort.InferenceSession(str(rec), sess_options=options, providers=providers)
        self.swap = ort.InferenceSession(str(swap), sess_options=options, providers=providers)
        if cuda and any("CUDAExecutionProvider" not in s.get_providers()
                        for s in (self.rec, self.swap)):
            raise RuntimeError("CUDA не загрузилась. Проверьте DLL и установку GPU.")
        graph = onnx.load(str(swap), load_external_data=False)
        emaps = [v for v in graph.graph.initializer if v.name in ("emap", "buff2fs")]
        if not emaps:
            raise RuntimeError("В модели inswapper отсутствует emap")
        self.emap = numpy_helper.to_array(emaps[0])
        self.cuda_detector = CudaDetector(MODELS / "buffalo_l" / "det_10g.onnx", options) if cuda else None
        if not cuda:
            self.det = cv2.FaceDetectorYN.create(
                "onnx", np.frombuffer(det.read_bytes(), np.uint8), np.empty(0, np.uint8),
                (320, 320), 0.75, 0.3, 5000)
        source = read_image(reference)
        if source is None:
            raise ValueError("Не удалось прочитать фото Снейпа")
        face = self.reference_face(source)
        if face is None:
            raise ValueError("На фото Снейпа лицо не найдено")
        self.source = source
        self.source_face = face
        self.head_style = head_style
        embedding = self.embedding(source, face)
        self.latent = embedding @ self.emap
        self.latent /= np.linalg.norm(self.latent)
        self.targets = []
        self.threshold = threshold
        for path in targets or []:
            target = read_image(path)
            found = self.reference_face(target) if target is not None else None
            if found is None:
                raise ValueError(f"На эталоне не найдено лицо: {path}")
            self.targets.append(self.embedding(target, found).reshape(-1))
        self.head_mask = self.hair_mask = None
        if head_mask:
            raw = cv2.imdecode(np.frombuffer(head_mask.read_bytes(), np.uint8),
                               cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape != source.shape[:2]:
                raise ValueError("Маска головы должна иметь размеры фото Снейпа")
            self.head_mask = raw.astype(np.float32) / 255
            self.hair_mask = self.head_mask.copy()
            x, y, w, h = face[:4]
            hole = np.zeros(raw.shape, np.uint8)
            cv2.ellipse(hole, (int(x + .5*w), int(y + .59*h)),
                        (int(.39*w), int(.40*h)), 0, 0, 360, 255, -1)
            hole = cv2.GaussianBlur(hole, (11, 11), 0).astype(np.float32) / 255
            self.hair_mask *= 1 - hole

    def embedding(self, image, face):
        crop, _ = align(image, face[4:14].reshape(5, 2), 112)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112),
                                    (127.5, 127.5, 127.5), swapRB=True)
        embedding = self.rec.run(None, {self.rec.get_inputs()[0].name: blob})[0]
        embedding = embedding.reshape(1, -1)
        embedding /= np.linalg.norm(embedding)
        return embedding

    def select(self, image, previous=None):
        faces = self.detect(image)
        if not self.targets:
            return choose_face(faces, previous)
        best, score = None, -1.0
        for face in faces:
            embedding = self.embedding(image, face).reshape(-1)
            similarity = max(float(embedding @ ref) for ref in self.targets)
            if similarity > score:
                best, score = face, similarity
        return best if score >= self.threshold else None

    def detect(self, image):
        if self.cuda_detector:
            return self.cuda_detector.detect(image)
        h, w = image.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(image)
        return [] if faces is None else faces

    def reference_face(self, image):
        face = choose_face(self.detect(image))
        if face is not None:
            return face
        h, w = image.shape[:2]
        px, py = round(w * .35), round(h * .35)
        padded = cv2.copyMakeBorder(image, py, py, px, px, cv2.BORDER_REPLICATE)
        face = choose_face(self.detect(padded))
        if face is not None:
            face = face.copy()
            face[0] -= px
            face[1] -= py
            face[4:14:2] -= px
            face[5:14:2] -= py
        return face

    def replace(self, image, face):
        if self.head_mask is not None and self.head_style == "photo":
            return self.add_head(image.copy(), face)
        crop, matrix = align(image, face[4:14].reshape(5, 2), 128)
        blob = cv2.dnn.blobFromImage(crop, 1 / 255.0, (128, 128),
                                    (0, 0, 0), swapRB=True)
        inputs = self.swap.get_inputs()
        names = {inputs[0].name: blob, inputs[1].name: self.latent.astype(np.float32)}
        result = self.swap.run(None, names)[0][0]
        result = np.clip(result.transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        h, w = image.shape[:2]
        inverse = cv2.invertAffineTransform(matrix)
        warped = cv2.warpAffine(result, inverse, (w, h))
        mask = np.zeros((128, 128), np.uint8)
        cv2.ellipse(mask, (64, 69), (52, 59), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        alpha = cv2.warpAffine(mask, inverse, (w, h)).astype(np.float32)[:, :, None] / 255
        output = np.clip(warped * alpha + image * (1 - alpha), 0, 255).astype(np.uint8)
        if self.head_mask is not None:
            output = self.add_head(output, face)
        return output

    def add_head(self, image, face):
        # Map the reference head to the target using the five facial landmarks.
        src = self.source_face[4:14].reshape(5, 2)
        dst = face[4:14].reshape(5, 2)
        matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if matrix is None:
            return image
        h, w = image.shape[:2]
        head = cv2.warpAffine(self.source, matrix, (w, h))
        full = cv2.warpAffine(self.head_mask, matrix, (w, h))
        x, y, fw, fh = face[:4]
        x0 = max(0, int(x - .5 * fw))
        y0 = max(0, int(y - .65 * fh))
        x1 = min(w, int(x + 1.5 * fw))
        y1 = min(h, int(y + 1.4 * fh))
        if x1 > x0 and y1 > y0:
            roi = image[y0:y1, x0:x1].copy()
            old = np.zeros(roi.shape[:2], np.uint8)
            cv2.ellipse(old, (int(x + .5*fw - x0), int(y + .3*fh - y0)),
                        (max(1, int(.78*fw)), max(1, int(.9*fh))),
                        0, 0, 360, 255, -1)
            uncovered = old.astype(np.float32) * (1 - full[y0:y1, x0:x1])
            erase = (uncovered > 100).astype(np.uint8) * 255
            if np.any(erase):
                scale = min(1.0, 384 / max(roi.shape[:2]))
                size = (max(1, round(roi.shape[1]*scale)),
                        max(1, round(roi.shape[0]*scale)))
                small = cv2.resize(roi, size)
                mask = cv2.resize(erase, size, interpolation=cv2.INTER_NEAREST)
                filled = cv2.inpaint(small, mask, 3, cv2.INPAINT_TELEA)
                filled = cv2.resize(filled, (roi.shape[1], roi.shape[0]))
                blend = cv2.GaussianBlur(erase, (7, 7), 0).astype(np.float32)[:, :, None] / 255
                image[y0:y1, x0:x1] = (filled * blend + roi * (1-blend)).astype(np.uint8)
        mask = self.head_mask if self.head_style == "photo" else self.hair_mask
        alpha = cv2.warpAffine(mask, matrix, (w, h))[:, :, None]
        return np.clip(head * alpha + image * (1 - alpha), 0, 255).astype(np.uint8)


def read_image(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser(description="Локальная замена лица в видео")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seconds", type=float, help="Ограничить длительность для пробы")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cancel-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--target-reference", type=Path, action="append",
                        help="Фото заменяемого персонажа, можно повторить")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Порог сходства с эталоном")
    parser.add_argument("--head-mask", type=Path,
                        help="Белая маска головы на фото Снейпа, чёрный фон")
    parser.add_argument("--head-style", choices=("photo", "animated"), default="photo",
                        help="Фото головы или лицо с мимикой и наложенными волосами")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() == args.input.resolve():
        raise ValueError("Выходной файл уже существует. Выберите новое имя.")
    if args.seconds is not None and args.seconds <= 0:
        raise ValueError("--seconds должно быть больше нуля")
    if not -1 <= args.threshold <= 1:
        raise ValueError("Порог должен быть от -1 до 1")
    swapper = Swapper(args.reference, args.cuda, args.target_reference,
                      args.threshold, args.head_mask, args.head_style)
    if args.input.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        image = read_image(args.input)
        if image is None:
            raise ValueError("Не удалось прочитать изображение")
        face = swapper.select(image)
        if face is None:
            raise ValueError("Лицо в исходном изображении не найдено")
        ok, encoded = cv2.imencode(args.output.suffix, swapper.replace(image, face))
        if not ok:
            raise RuntimeError("Не удалось записать изображение")
        args.output.write_bytes(encoded.tobytes())
        return
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg не найден в PATH")
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise ValueError("Не удалось открыть видео")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or w <= 0 or h <= 0:
        cap.release()
        raise ValueError("Не удалось определить параметры видео")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.seconds is not None:
        total = min(total, round(args.seconds * fps)) if total > 0 else round(args.seconds * fps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="swap_", dir=args.output.parent) as temp:
        silent = Path(temp) / "silent.mp4"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                   "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(silent)]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        previous, missing, count, changed = None, 0, 0, 0
        last_report = 0.0
        try:
            while args.seconds is None or count < round(args.seconds * fps):
                if args.cancel_file and args.cancel_file.exists():
                    raise RuntimeError("Обработка остановлена")
                ok, frame = cap.read()
                if not ok:
                    break
                face = swapper.select(frame, previous)
                if face is not None:
                    frame = swapper.replace(frame, face)
                    previous, missing = face, 0
                    changed += 1
                else:
                    missing += 1
                    if missing > 15:
                        previous = None
                proc.stdin.write(frame.tobytes())
                count += 1
                if args.progress and time.monotonic() - last_report >= 0.5:
                    print(f"PROGRESS {count} {total} {changed}", flush=True)
                    last_report = time.monotonic()
                if count % 100 == 0:
                    print(f"Кадров: {count}, заменено: {changed}", flush=True)
        finally:
            cap.release()
            proc.stdin.close()
            code = proc.wait()
        if code or count == 0:
            raise RuntimeError(f"Ошибка кодирования видео: {code}")
        mux = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
               "-i", str(silent), "-i", str(args.input), "-map", "0:v:0",
               "-map", "1:a?", "-c:v", "copy", "-c:a", "aac",
               "-shortest", "-movflags", "+faststart", str(args.output)]
        subprocess.run(mux, check=True)
        print(f"Готово: {args.output}. Заменено кадров {changed} из {count}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)
