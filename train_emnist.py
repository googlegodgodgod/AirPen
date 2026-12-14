"""Train and evaluate the letter CNN on the fixed EMNIST Letters splits."""

import argparse
import io
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from engine import letter_features
from letter_cnn import LetterCNN


DATA_URL = ("https://huggingface.co/datasets/tanganke/emnist_letters/resolve/"
            "4236c26fe034bc5b23851adc00067fa87b8ac16b/emnist-letters/")


def load_split(directory, split):
    path = directory / f"{split}-00000-of-00001.parquet"
    if not path.exists():
        partial = path.with_suffix(".part")
        urlretrieve(DATA_URL + path.name, partial)
        partial.replace(path)

    images, labels = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                features = letter_features(image.transpose(Image.Transpose.TRANSPOSE))
            images.append(np.rint(features * 255).astype(np.uint8).reshape(1, 24, 24))
            labels.append(row["label"])
    return torch.from_numpy(np.stack(images)), torch.tensor(labels)


def augment(images):
    batch_size = len(images)
    noise = torch.rand((batch_size, 6), device=images.device) - 0.5
    matrix = images.new_zeros((batch_size, 2, 3))
    angle = noise[:, 0] * 0.42
    matrix[:, 0, 0] = angle.cos() + noise[:, 1] * 0.28
    matrix[:, 1, 1] = angle.cos() + noise[:, 2] * 0.28
    matrix[:, 0, 1] = -angle.sin() + noise[:, 3] * 0.22
    matrix[:, 1, 0] = angle.sin()
    matrix[:, :, 2] = noise[:, 4:6] * 0.28
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False).contiguous(memory_format=torch.channels_last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("emnist_data"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("letters_cnn.pt"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    args.data.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_images, train_labels = load_split(args.data, "train")
    test_images, test_labels = load_split(args.data, "test")
    print(f"Loaded {len(train_labels)} train and {len(test_labels)} test letters on {device}.", flush=True)

    model = LetterCNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for indices in torch.randperm(len(train_labels)).split(256):
            images = train_images[indices].to(device, dtype=torch.float32).div_(255)
            labels = train_labels[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(augment(images)), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(labels)
        schedule.step()
        print(f"epoch={epoch + 1}/{args.epochs}, loss={epoch_loss / len(train_labels):.4f}", flush=True)

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in zip(test_images.split(256), test_labels.split(256)):
            images = images.to(device, dtype=torch.float32, memory_format=torch.channels_last).div_(255)
            correct += (model(images).argmax(1) == labels.to(device)).sum().item()
    temporary = args.output.with_suffix(".part")
    torch.save(model.cpu().state_dict(), temporary)
    temporary.replace(args.output)
    print(f"train={len(train_labels)}, correct={correct}, test={len(test_labels)}, "
          f"accuracy={correct / len(test_labels):.4%}", flush=True)


if __name__ == "__main__":
    main()
