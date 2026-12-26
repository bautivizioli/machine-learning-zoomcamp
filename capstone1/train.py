"""Train the final waste classifier and export it to ONNX.

Uses the configuration selected in notebooks/notebook.ipynb: a frozen
pretrained backbone used as feature extractor plus a small head on top.
The head is trained on train + validation (80% of the data) and the model
is evaluated on the test set.
"""

import hashlib
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "trashnet"
MODEL_DIR = BASE_DIR / "models"
ONNX_PATH = MODEL_DIR / "waste_classifier.onnx"
META_PATH = MODEL_DIR / "model_metadata.json"

SEED = 42
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# selected in the notebook
BACKBONE = "mobilenet_v3_large"
INNER_SIZE = 512
DROPOUT = 0.5
LEARNING_RATE = 0.003
EPOCHS = 12
BATCH_SIZE = 32


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_data():
    rows = []
    for class_dir in sorted(DATA_DIR.iterdir()):
        if class_dir.is_dir():
            for path in sorted(class_dir.glob("*.jpg")):
                rows.append({"path": str(path), "label": class_dir.name})

    if not rows:
        raise FileNotFoundError(f"No images found in {DATA_DIR}. Run ./download_data.sh first.")

    df = pd.DataFrame(rows)

    # 3 photos appear twice with different labels, they are removed (see notebook)
    df["md5"] = df.path.apply(lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest())
    df = df[~df.duplicated("md5", keep=False)].reset_index(drop=True)

    classes = sorted(df.label.unique())
    df["y"] = df.label.map({c: i for i, c in enumerate(classes)})
    return df, classes


def split_data(df):
    # same 60/20/20 split as the notebook, then train and val are merged
    df_full_train, df_test = train_test_split(df, test_size=0.2, stratify=df.y, random_state=SEED)
    df_train, df_val = train_test_split(df_full_train, test_size=0.25, stratify=df_full_train.y, random_state=SEED)
    df_full_train = pd.concat([df_train, df_val]).reset_index(drop=True)
    return df_full_train, df_test.reset_index(drop=True)


eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class WasteDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df.path.tolist()
        self.labels = df.y.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def load_backbone(name):
    if name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        n_features = model.classifier[0].in_features
        model.classifier = nn.Identity()
    elif name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        n_features = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        n_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
    else:
        raise ValueError(f"Unknown backbone: {name}")
    return model, n_features


def make_head(n_features, inner_size, dropout, n_classes):
    if inner_size == 0:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, n_classes))
    return nn.Sequential(
        nn.Linear(n_features, inner_size),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(inner_size, n_classes),
    )


@torch.no_grad()
def extract_features(backbone, df, device):
    loader = DataLoader(WasteDataset(df, eval_transform), batch_size=64, shuffle=False)
    backbone.eval().to(device)
    return torch.cat([backbone(x.to(device)).cpu() for x, _ in loader])


def train_head(X, y, n_features, n_classes):
    torch.manual_seed(SEED)
    head = make_head(n_features, INNER_SIZE, DROPOUT, n_classes)
    optimizer = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        head.train()
        perm = torch.randperm(len(X))
        total_loss = 0
        for i in range(0, len(X), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            loss = criterion(head(X[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        print(f"epoch {epoch + 1:02d}/{EPOCHS} | loss {total_loss / len(X):.4f}")

    return head.eval()


def evaluate(head, X_test, df_test, classes):
    with torch.no_grad():
        preds = head(X_test).argmax(1).numpy()

    acc = accuracy_score(df_test.y, preds)
    f1 = f1_score(df_test.y, preds, average="macro")
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Test macro F1: {f1:.4f}\n")
    print(classification_report(df_test.y, preds, target_names=classes, digits=3))
    return {"test_accuracy": round(acc, 4), "test_macro_f1": round(f1, 4)}


def export(backbone, head, classes, metrics):
    MODEL_DIR.mkdir(exist_ok=True)

    # backbone + head in a single model
    model = nn.Sequential(backbone, head).to("cpu").eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    torch.onnx.export(
        model, dummy, str(ONNX_PATH),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    metadata = {
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "mean": MEAN,
        "std": STD,
        "backbone": BACKBONE,
        "inner_size": INNER_SIZE,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        **metrics,
    }
    META_PATH.write_text(json.dumps(metadata, indent=2))

    print(f"Model saved to {ONNX_PATH}")
    print(f"Metadata saved to {META_PATH}")


if __name__ == "__main__":
    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}")

    df, classes = load_data()
    df_full_train, df_test = split_data(df)
    print(f"Train images: {len(df_full_train)}, test images: {len(df_test)}")

    backbone, n_features = load_backbone(BACKBONE)
    print("Extracting features...")
    X_train = extract_features(backbone, df_full_train, device)
    X_test = extract_features(backbone, df_test, device)
    y_train = torch.tensor(df_full_train.y.values)

    head = train_head(X_train, y_train, n_features, len(classes))
    metrics = evaluate(head, X_test, df_test, classes)
    export(backbone, head, classes, metrics)
