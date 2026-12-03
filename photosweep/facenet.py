"""Finding faces and turning each into 512 numbers, on the CPU.

YuNet (MIT, through OpenCV) finds the faces and their eyes, nose and mouth
corners. Each face is turned upright and scaled to 112 x 112 from those five
points, and AuraFace (Apache-2.0, through onnxruntime) turns it into an
embedding in which one person's faces sit close together. Both licences allow
any use, unlike InsightFace's better-known models (research only). Nothing
here touches the network or the database. fetch_faces.py gets the models.
"""
import os

import numpy as np

from . import classifier  # noqa: F401  (sets ORT_DISABLE_TELEMETRY before onnxruntime can load)
from . import config, imaging

DIM = 512
VERSION = "yunet-2023mar+auraface-v1"  # stored with each scanned file: vectors of two models never compare
# Two passes: YuNet misses faces over about 300 px, so the small one catches close-ups.
SIDES = (1600, 480)
CROP_PX = 192
# Where the five points sit in a 112 x 112 ArcFace crop: eyes, nose, mouth corners.
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float64)


def model_paths():
    return os.path.join(config.FACES_MODELS, "yunet.onnx"), os.path.join(config.FACES_MODELS, "auraface.onnx")


def available():
    return all(os.path.isfile(p) for p in model_paths())


def iou(a, b):
    """Overlap of two (x, y, w, h) boxes, 0 to 1."""
    x = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - x * y
    return float(x * y / union) if union > 0 else 0.0


def distinct(found):
    """The most certain of each set of overlapping boxes. Rows are YuNet's:
    x, y, w, h, five points, score."""
    keep = []
    for r in sorted(found, key=lambda r: -r[14]):
        if all(iou(r[:4], q[:4]) < 0.4 for q in keep):
            keep.append(r)
    return keep


def upright(points):
    """The 2 x 3 matrix that turns, scales and shifts `points` (5 x 2) onto
    TEMPLATE with the least squared error, never mirroring (Umeyama)."""
    src = np.asarray(points, np.float64)
    ms, mt = src.mean(0), TEMPLATE.mean(0)
    s, t = src - ms, TEMPLATE - mt
    U, D, Vt = np.linalg.svd(t.T @ s / len(src))
    sign = np.array([1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt)) or 1.0])
    R = U @ np.diag(sign) @ Vt
    var = (s ** 2).sum() / len(src)
    if not var > 0:
        raise ValueError("the five points are one point")
    k = (D * sign).sum() / var
    return np.hstack([k * R, (mt - k * R @ ms)[:, None]])


def load_picture(path):
    """The picture as the detector sees it: upright, RGB, long side at most 1600."""
    img, *_ = imaging.open_image(path, SIDES[0])
    img.thumbnail((SIDES[0], SIDES[0]))
    return img


def crop(img, box):
    """A square around a face with room to recognise it by, as JPEG bytes for
    the People page. `box` is in fractions of the picture."""
    w, h = img.size
    side = max(box[2] * w, box[3] * h) * 1.6
    cx, cy = (box[0] + box[2] / 2) * w, (box[1] + box[3] / 2) * h
    side = min(side, w, h)
    x = min(max(0.0, cx - side / 2), w - side)
    y = min(max(0.0, cy - side / 2), h - side)
    return imaging.jpeg_bytes(img.crop((round(x), round(y), round(x + side), round(y + side))), CROP_PX)


class FaceNet:
    def __init__(self, threads=2):
        import cv2
        import onnxruntime as ort
        ort.disable_telemetry_events()
        yunet, auraface = model_paths()
        cv2.setNumThreads(threads)
        self.cv2 = cv2
        self.det = cv2.FaceDetectorYN.create(yunet, "", (320, 320), 0.6, 0.3, 500)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.net = ort.InferenceSession(auraface, so, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        found = []
        for side in SIDES:
            k = min(1.0, side / max(h, w))
            im = bgr if k == 1.0 else self.cv2.resize(bgr, (max(1, round(w * k)), max(1, round(h * k))))
            self.det.setInputSize((im.shape[1], im.shape[0]))
            _, rows = self.det.detect(im)
            for r in rows if rows is not None else ():
                r = r.copy()
                r[:14] /= k
                found.append(r)
        return distinct(found)

    def embed(self, bgr, points):
        face = self.cv2.warpAffine(bgr, upright(points), (112, 112), flags=self.cv2.INTER_LINEAR)
        x = (face[:, :, ::-1].astype(np.float32) - 127.5) / 127.5
        v = self.net.run(None, {self.input: x.transpose(2, 0, 1)[None]})[0].ravel().astype(np.float32)
        n = float(np.linalg.norm(v))
        if not n > 0:
            raise ValueError("empty face embedding")
        return v / n

    def detect_in_box(self, path, box, pad=0.6):
        """Re-detect inside the owner's drawn `box` to win the five landmarks a
        plain box lacks. The main pass downscales to 1600 and so misses a face
        that is small in the frame; cropped tight it fills the view and YuNet
        finds it, with no min-score or min-size floor applied -- the owner has
        already said a face is here. `box` and the returned box are x, y, w, h
        as fractions of the picture. Returns a dict of box, vec, crop and score,
        or None when no detected face overlaps the box."""
        img, *_ = imaging.open_image(path, 4000)  # draft() only reduces, so this is near-native
        W, H = img.size
        bx, by, bw, bh = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        x0, y0 = max(0, int(bx - bw * pad)), max(0, int(by - bh * pad))
        x1, y1 = min(W, int(bx + bw * (1 + pad))), min(H, int(by + bh * (1 + pad)))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        sub = img.crop((x0, y0, x1, y1))
        sw, sh = sub.size
        bgr = np.ascontiguousarray(np.asarray(sub)[:, :, ::-1])
        want = (bx - x0, by - y0, bw, bh)  # the owner's box in the crop's own pixels
        best = max(self.detect(bgr), key=lambda r: iou(r[:4], want), default=None)
        if best is None or iou(best[:4], want) < 0.1:
            return None
        vec = self.embed(bgr, best[4:14].reshape(5, 2))
        bxp, byp, bwp, bhp = (float(best[i]) for i in range(4))
        return {"box": [(bxp + x0) / W, (byp + y0) / H, bwp / W, bhp / H], "vec": vec,
                "crop": crop(sub, [bxp / sw, byp / sh, bwp / sw, bhp / sh]), "score": float(best[14])}

    def faces(self, path):
        """Every face worth keeping in one picture: dicts of box (fractions of
        the picture), score, vec and crop (JPEG bytes)."""
        img = load_picture(path)
        bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
        h, w = bgr.shape[:2]
        out = []
        for r in self.detect(bgr):
            box = [float(r[0] / w), float(r[1] / h), float(r[2] / w), float(r[3] / h)]
            if r[14] < config.FACE_MIN_SCORE or min(box[2], box[3]) < config.FACE_MIN_SIZE:
                continue
            out.append({"box": box, "score": float(r[14]), "vec": self.embed(bgr, r[4:14].reshape(5, 2)),
                        "crop": crop(img, box)})
        return out
