import io
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "waste_classifier.onnx"
META_PATH = BASE_DIR / "models" / "model_metadata.json"

# which bin each class goes to, used in the API response
BINS = {
    "cardboard": "paper and cardboard",
    "paper": "paper and cardboard",
    "glass": "glass",
    "metal": "plastic and metal",
    "plastic": "plastic and metal",
    "trash": "general waste",
}

metadata = json.loads(META_PATH.read_text())
classes = metadata["classes"]
image_size = metadata["image_size"]
mean = np.array(metadata["mean"], dtype=np.float32)
std = np.array(metadata["std"], dtype=np.float32)

# one thread per prediction: by default onnxruntime uses all the cores of the machine,
# which is very slow when the container has a CPU limit
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(str(MODEL_PATH), options, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    # phone photos can be stored rotated, this puts them upright
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((image_size, image_size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - mean) / std
    return x.transpose(2, 0, 1)[np.newaxis]


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def predict(image_bytes):
    x = preprocess(image_bytes)
    logits = session.run(None, {input_name: x})[0][0]
    probs = softmax(logits)

    best = int(probs.argmax())
    label = classes[best]

    return {
        "class": label,
        "probability": round(float(probs[best]), 4),
        "bin": BINS[label],
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    result = predict(Path(sys.argv[1]).read_bytes())
    print(json.dumps(result, indent=2))
