import json
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.models.cnn_model import build_model


def convert_to_rgb(image: Image.Image) -> Image.Image:
    """Convert PIL image to RGB (pickle-safe)."""
    return image.convert("RGB")


def resolve_project_root() -> Path:
    """Resolve the repository root directory regardless of script depth."""
    current = Path(__file__).resolve()
    for candidate in current.parents:
        if (candidate / "dataset").exists() or (candidate / "notebooks").exists():
            return candidate
    return current.parents[2]


# =====================================
# 1. Best Practical Hyperparameters
# =====================================

ARCH = "resnet18"          # الأقوى دقة وتعميمًا؛ يمكن تغييرها إلى "custom_cnn"
EPOCHS = 15
BATCH_SIZE = 16
HEAD_LR = 1e-3             # معدل تعلم رأس التصنيف
BACKBONE_LR = 1e-4         # معدل تعلم منخفض للـ backbone لتجنب تخريب الأوزان الجاهزة
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.3
LABEL_SMOOTHING = 0.05
IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_ROOT = resolve_project_root()
DATA_DIR = PROJECT_ROOT / "dataset"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


# =====================================
# 2. Pipeline & DataLoaders
# =====================================

def get_default_transforms() -> dict[str, transforms.Compose]:
    base_steps = [
        transforms.Lambda(convert_to_rgb),
        transforms.Resize(IMAGE_SIZE),
    ]
    aug_steps = [
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
    ]
    norm_steps = [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return {
        "train": transforms.Compose(base_steps + aug_steps + norm_steps),
        "valid": transforms.Compose(base_steps + norm_steps),
        "test": transforms.Compose(base_steps + norm_steps),
    }


def build_weighted_sampler(targets: list[int]) -> WeightedRandomSampler:
    class_counts = torch.bincount(torch.tensor(targets))
    class_weights = 1.0 / class_counts.float()
    sample_weights = [class_weights[label].item() for label in targets]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def load_dataloaders() -> tuple[dict[str, DataLoader], list[str], dict[int, str]]:
    for split in ("train", "valid", "test"):
        split_dir = DATA_DIR / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Missing split directory: {split_dir} (Resolved PROJECT_ROOT: {PROJECT_ROOT})"
            )

    pipeline_file = ARTIFACTS_DIR / "preprocess_pipeline.pt"
    if pipeline_file.exists():
        bundle = torch.load(pipeline_file, map_location="cpu", weights_only=False)
        transform_dict = bundle.get("transforms", get_default_transforms())
    else:
        transform_dict = get_default_transforms()

    train_ds = ImageFolder(root=str(DATA_DIR / "train"), transform=transform_dict["train"])
    valid_ds = ImageFolder(root=str(DATA_DIR / "valid"), transform=transform_dict["valid"])
    test_ds = ImageFolder(root=str(DATA_DIR / "test"), transform=transform_dict["test"])

    train_sampler = build_weighted_sampler(train_ds.targets)

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            sampler=train_sampler,
            shuffle=False,
            num_workers=0,
        ),
        "valid": DataLoader(
            valid_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),
    }

    class_names = train_ds.classes
    idx_to_class = {idx: name for idx, name in enumerate(class_names)}
    return loaders, class_names, idx_to_class


def build_optimizer_groups(model: nn.Module, arch: str) -> optim.Optimizer:
    if arch.lower() == "resnet18":
        backbone_params = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
        head_params = list(model.fc.parameters())
        return optim.AdamW(
            [
                {"params": backbone_params, "lr": BACKBONE_LR},
                {"params": head_params, "lr": HEAD_LR},
            ],
            weight_decay=WEIGHT_DECAY,
        )

    return optim.AdamW(model.parameters(), lr=3e-4, weight_decay=WEIGHT_DECAY)


# =====================================
# 3. Train & Evaluation Functions
# =====================================

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_training else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if is_training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return running_loss / total, correct / total


def main() -> None:
    dataloaders, class_names, idx_to_class = load_dataloaders()
    num_classes = len(class_names)

    print("Project    :", PROJECT_ROOT)
    print("Device     :", DEVICE)
    print("Arch       :", ARCH)
    print("Classes    :", class_names)

    model = build_model(
        num_classes=num_classes,
        arch=ARCH,
        dropout_rate=DROPOUT_RATE,
        pretrained=True,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = build_optimizer_groups(model, ARCH)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_model_path = ARTIFACTS_DIR / "best_model.pt"
    metrics_path = ARTIFACTS_DIR / "training_metrics.json"

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, dataloaders["train"], criterion, optimizer)
        val_loss, val_acc = run_epoch(model, dataloaders["valid"], criterion, optimizer=None)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}",
            flush=True,
        )

        is_better = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "arch": ARCH,
                    "model_state_dict": model.state_dict(),
                    "val_acc": best_val_acc,
                    "val_loss": best_val_loss,
                    "class_names": class_names,
                    "idx_to_class": idx_to_class,
                    "image_size": IMAGE_SIZE,
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                },
                best_model_path,
            )

    best_ckpt = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_acc = run_epoch(model, dataloaders["test"], criterion, optimizer=None)

    print("\n========== FINAL RESULT ==========")
    print(f"Best Epoch   : {best_epoch}")
    print(f"Best Val Acc : {best_val_acc:.4f}")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Test Acc     : {test_acc:.4f}")
    print(f"Test Loss    : {test_loss:.4f}")
    print(f"Saved Model  : {best_model_path}")

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch": ARCH,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "best_val_loss": best_val_loss,
                "test_acc": test_acc,
                "test_loss": test_loss,
                "history": history,
            },
            f,
            indent=4,
        )


if __name__ == "__main__":
    main()