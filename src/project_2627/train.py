import argparse
from pathlib import Path
from torchvision import transforms

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from .dataset import DATASET_ROOT, HieroglyphsDataset
from .model import build_model


def get_device(force: str = "auto") -> torch.device:
    force = force.lower()
    if force not in {"auto", "cpu", "cuda"}:
        raise ValueError("force must be 'auto', 'cpu', or 'cuda'")
    if force == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if force == "auto":
        force = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(force)


def train_model(
    output_folder: Path,
    device: torch.device,
    root_dir: Path = DATASET_ROOT,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    seed: int = 42,
    min_images_per_class: int = 15,
    augment: bool = False,
    rotation_degrees: float = 10.0,
    model_name: str = "cnn",
    dropout: float = 0.1,
    pretrained: bool = True,
    fine_tune_layer4: bool = True,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    image_size = (224, 224) if model_name == "resnet18" else (64, 64)
    invert = transforms.Lambda(lambda img: transforms.functional.invert(img))

    train_steps = [
        transforms.Resize(image_size),
        invert,
    ]
    if augment:
        train_steps.append(transforms.RandomRotation(degrees=rotation_degrees, fill=0))
    train_steps.append(transforms.ToTensor())

    eval_steps = [
        transforms.Resize(image_size),
        invert,
        transforms.ToTensor(),
    ]

    train_dataset = HieroglyphsDataset(
        root_dir=root_dir,
        split="train",
        seed=seed,
        min_images_per_class=min_images_per_class,
        transform=transforms.Compose(train_steps),
    )

    val_dataset = HieroglyphsDataset(
        root_dir=root_dir,
        split="val",
        seed=seed,
        min_images_per_class=min_images_per_class,
        transform=transforms.Compose(eval_steps),
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    counts = torch.bincount(
        torch.tensor([label for _, label in train_dataset.samples]),
        minlength=len(train_dataset.class_names),
    ).float()
    weights = (counts.sum() / (len(counts) * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model(
        name=model_name,
        num_classes=len(train_dataset.class_names),
        input_channels=1,
        dropout=dropout,
        pretrained=pretrained,
        fine_tune_layer4=fine_tune_layer4,
    ).to(device)

    if model_name == "resnet18":
        backbone_params = [
            p for name, p in model.backbone.named_parameters()
            if p.requires_grad and not name.startswith("fc.")
        ]
        head_params = [p for p in model.backbone.fc.parameters() if p.requires_grad]
        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": learning_rate * 0.1})
        if head_params:
            param_groups.append({"params": head_params, "lr": learning_rate})
        optimizer = torch.optim.Adam(param_groups)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output_folder.mkdir(parents=True, exist_ok=True)
    best_model_path = output_folder / "best_model.pth"
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_val_f1 = -1.0
    class_labels = list(range(len(train_dataset.class_names)))

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
        train_loss /= len(train_dataset)

        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss += criterion(logits, labels).item() * labels.size(0)
                val_preds.extend(logits.argmax(dim=1).cpu().tolist())
                val_targets.extend(labels.tolist())
        val_loss /= len(val_dataset)
        val_f1 = f1_score(
            val_targets,
            val_preds,
            labels=class_labels,
            average="macro",
            zero_division=0,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss

        print(
            f"Epoch {epoch + 1}/{epochs}: train loss={train_loss:.4f}, "
            f"val loss={val_loss:.4f}, val macro-F1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": train_dataset.class_names,
                    "num_classes": len(train_dataset.class_names),
                    "input_channels": 1,
                    "model_name": model_name,
                    "dropout": dropout,
                    "fine_tune_layer4": fine_tune_layer4
                },
                best_model_path,
            )

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(train_losses, label="Train")
    axis.plot(val_losses, label="Validation")
    axis.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Training history")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_folder / "loss_plot.png")
    plt.close(figure)
    print(
        f"Best validation loss: {best_val_loss:.4f}; "
        f"Best validation macro-F1: {best_val_f1:.4f}; checkpoint: {best_model_path}"
    )
    return {"train_loss": train_losses, "val_loss": val_losses}


def main():
    parser = argparse.ArgumentParser(description="Train the hieroglyph classifier")
    parser.add_argument("--root-dir", type=Path, default=DATASET_ROOT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-images-per-class", type=int, default=15)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--rotation-degrees", type=float, default=10.0)
    parser.add_argument("--model", choices=("linear", "cnn"), default="cnn")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    args = parser.parse_args()

    output_folder = Path(__file__).resolve().parents[2] / "outs" / "project_2627"
    device = get_device(args.device)
    print(f"Using device: {device}")
    train_model(
        output_folder,
        device,
        args.root_dir,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
        args.min_images_per_class,
        augment=args.augment,
        rotation_degrees=args.rotation_degrees,
        model_name=args.model,
        dropout=args.dropout,
    )


if __name__ == "__main__":
    main()
