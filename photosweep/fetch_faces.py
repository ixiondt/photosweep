"""Download the two face models, each pinned to one revision and checked.

    python -m photosweep.fetch_faces /data/models

YuNet (OpenCV Zoo, MIT) finds faces; AuraFace v1 (fal, Apache-2.0) tells them
apart. About 260 MB, so they are not in the image: People is off by default.
A file that does not match its SHA-256 is refused. Standard library only.
"""
import hashlib
import os
import sys
import urllib.request

HUB = "https://huggingface.co"
MODELS = {
    "yunet.onnx": (
        f"{HUB}/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/"
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "auraface.onnx": (
        f"{HUB}/fal/AuraFace-v1/resolve/af6d057c9b0ec4071d4c49c80e3539258798b609/glintr100.onnx",
        "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60"),
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(folder):
    os.makedirs(folder, exist_ok=True)
    for name, (url, sha) in MODELS.items():
        dest = os.path.join(folder, name)
        if os.path.isfile(dest) and digest(dest) == sha:
            print(f"{dest} already present and verified")
            continue
        tmp = dest + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "photosweep-fetch-model"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        if digest(tmp) != sha:
            os.remove(tmp)
            raise SystemExit(f"{name}: the download does not match its SHA-256")
        os.replace(tmp, dest)
        print(f"{dest} fetched and verified")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    fetch(sys.argv[1])
