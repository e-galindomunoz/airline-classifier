import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pathlib import Path
import json

torch.manual_seed(42)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print(f"Using device: {device}")

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

processed_dir = Path("data/processed")

train_dataset = datasets.ImageFolder(
    root=processed_dir / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root=processed_dir / "val",
    transform=eval_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)

print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")

print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Classes: {train_dataset.classes}")
print(f"Class mapping: {train_dataset.class_to_idx}")

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

print(model.fc)

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, len(train_dataset.classes))
model = model.to(device)
print(model.fc)

# loads best baseline checkpoint 
model.load_state_dict(
    torch.load(
        "models/baseline_best.pth",
        map_location=device,
        weights_only=True
    )
)

# unfreezes layer4
for param in model.layer4.parameters():
    param.requires_grad = True

criterion = nn.CrossEntropyLoss()

# lower learning rate 
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)

num_epochs = 20

def train_one_epoch(model, loader, criterion, optimizer, device):
    # keeps pretrained model in eval mode
    model.eval()
    model.fc.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    
    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy

def validate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)
        
    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy

best_val_accuracy = -1.0
history = []

# permits 5 epochs without improving
patience = 5
epochs_without_improvement = 0

model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)

trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print(f"Trainable parameters: {trainable_params:,}")

for epoch in range(num_epochs):
    train_loss, train_accuracy = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )

    val_loss, val_accuracy = validate(
        model, val_loader, criterion, device
    )

    print(f"Epoch {epoch + 1}/{num_epochs}")
    print(f"Train Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2%}")
    print(f"Val Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2%}")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })
    
    # saves best checkpoint
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        torch.save(
            model.state_dict(),
            model_dir / "finetuned_best.pth"
        )
        print("best model saved")
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
    
    # stops early if validation accuracy stops improving
    if epochs_without_improvement >= patience:
        print(f"patience is over at epoch {epoch + 1}")
        break


results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)

#saves training and validation results
with open(results_dir / "finetuned_history.json", "w") as f:
    json.dump(history, f, indent=4)

print(f"Best validation accuracy: {best_val_accuracy:.2%}")