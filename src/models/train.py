from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from src.data_loader import get_data_loaders
from src.models.cnn_model import CurrencyCNN


# =====================================
# 1. Hyperparameters
# =====================================

EPOCHS = 12
LEARNING_RATE = 0.0001
BATCH_SIZE = 16
WEIGHT_DECAY = 0.0005
PATIENCE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# 2. Load Dataset
# =====================================

train_loader, valid_loader, _test_loader, class_names = get_data_loaders(
    data_dir="notebooks/merged_dataset",
    img_size=224,
    batch_size=BATCH_SIZE,
    num_workers=0
)

num_classes = len(class_names)

print("Classes:", class_names)
print("Number of classes:", num_classes)
print("Device:", DEVICE)


# =====================================
# 3. Initialize Model
# =====================================

model = CurrencyCNN(num_classes=num_classes).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# =====================================
# 4. Checkpoint Paths
# =====================================

checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

baseline_path = checkpoint_dir / "best_model.pth"
best_path = checkpoint_dir / "best_model_regularized.pth"
last_path = checkpoint_dir / "last_model_regularized.pth"

if not baseline_path.exists():
    raise FileNotFoundError("Baseline checkpoint not found!")


# =====================================
# 5. Load Baseline Weights
# =====================================

checkpoint = torch.load(
    baseline_path,
    map_location=DEVICE
)

if checkpoint["class_names"] != class_names:
    raise ValueError("Class names do not match!")

model.load_state_dict(checkpoint["model_state_dict"])

baseline_valid_loss = checkpoint["validation_loss"]
start_epoch = checkpoint["epoch"]

# New optimizer: intentionally not restoring old Adam state
best_valid_loss = float("inf")
epochs_without_improvement = 0

print("\n========== NEW REGULARIZATION EXPERIMENT ==========")
print("Starting from baseline epoch:", start_epoch)
print("Baseline Validation Loss:", baseline_valid_loss)


# =====================================
# 6. Helper Function: Safe Checkpoint
# =====================================

def save_checkpoint(path, data):
    temporary_path = path.with_name(path.stem + ".tmp")
    torch.save(data, temporary_path)
    temporary_path.replace(path)


# =====================================
# 7. Training Loop
# =====================================

for epoch in range(start_epoch, start_epoch + EPOCHS):

    model.train()
    running_train_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_train_loss += loss.item() * images.size(0)

    train_loss = (
        running_train_loss / len(train_loader.dataset)
    )


    # =================================
    # 8. Validation
    # =================================

    model.eval()
    running_valid_loss = 0.0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_valid_loss += (
                loss.item() * images.size(0)
            )

    valid_loss = (
        running_valid_loss / len(valid_loader.dataset)
    )


    # =================================
    # 9. Learning Rate Scheduler
    # =================================

    scheduler.step(valid_loss)

    current_lr = optimizer.param_groups[0]["lr"]
    print(
        f"\nEpoch [{epoch + 1}/{start_epoch + EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Validation Loss: {valid_loss:.4f} "
        f"LR: {current_lr:.6f}",
        flush=True
    )


    # =================================
    # 10. Prepare Checkpoint Data
    # =================================

    checkpoint_data = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "class_names": class_names,
        "validation_loss": valid_loss,
        "hyperparameters": {
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "weight_decay": WEIGHT_DECAY,
            "dropout": 0.5,
            "optimizer": "AdamW"
        }
    }


    # =================================
    # 11. Save Last Checkpoint Every Epoch
    # =================================

    save_checkpoint(last_path, checkpoint_data)

    print("Latest checkpoint saved!", flush=True)


    # =================================
    # 12. Save Best Model
    # =================================

    if valid_loss < best_valid_loss:

        best_valid_loss = valid_loss
        epochs_without_improvement = 0

        save_checkpoint(best_path, checkpoint_data)

        print("Best model saved!", flush=True)

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement: "
            f"{epochs_without_improvement}/{PATIENCE}",
            flush=True
        )


    # =================================
    # 13. Early Stopping
    # =================================

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered!", flush=True)
        break


# =====================================
# 14. Training Summary
# =====================================

print("\n========== TRAINING FINISHED ==========")

print("Baseline Validation Loss:", baseline_valid_loss)
print("Best New Validation Loss:", best_valid_loss)

print("Best Model:", best_path)
print("Last Checkpoint:", last_path)

print("Best Checkpoint Exists:", best_path.exists())
print("Last Checkpoint Exists:", last_path.exists())