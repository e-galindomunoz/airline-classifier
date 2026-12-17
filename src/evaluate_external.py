import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
import json

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

processed_dir = Path("data/processed")

test_dataset = datasets.ImageFolder(
    root=Path("data/external_test"),
    transform=eval_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

print(f"Test batches: {len(test_loader)}")

print(f"Test images: {len(test_dataset)}")
print(f"Classes: {test_dataset.classes}")
print(f"Class mapping: {test_dataset.class_to_idx}")

def load_model(checkpoint_path, device):
    model = models.resnet18(
        weights=None
    )

    model.fc = nn.Linear(model.fc.in_features, len(test_dataset.classes))

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)

    model.eval()

    return model

baseline_model = load_model("models/baseline_best.pth", device)
print("Baseline model loaded successfully")

finetuned_model = load_model("models/finetuned_best.pth", device)
print("Fine-tuned model loaded successfully")

def evaluate_model(model, loader, device):
    model.eval()

    all_predictions = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    
    accuracy = correct / total

    return accuracy, all_labels, all_predictions

baseline_accuracy, baseline_labels, baseline_predictions = evaluate_model(
    baseline_model, test_loader, device
)

print(f"Baseline test accuracy: {baseline_accuracy:.2%}")

finetuned_accuracy, finetuned_labels, finetuned_predictions = evaluate_model(
    finetuned_model, test_loader, device
)

print(f"Finetuned test accuracy: {finetuned_accuracy:.2%}")

baseline_cm = confusion_matrix(
    baseline_labels,
    baseline_predictions,
    labels=range(len(test_dataset.classes))
)

print("Baseline confusion matrix:")
print(baseline_cm)

finetuned_cm = confusion_matrix(
    finetuned_labels,
    finetuned_predictions,
    labels=range(len(test_dataset.classes))
)

print("Finetuned confusion matrix:")
print(finetuned_cm)

print("Baseline classification report:")

print(classification_report(
    baseline_labels,
    baseline_predictions,
    labels=range(len(test_dataset.classes)),
    target_names=test_dataset.classes,
    zero_division=0
))

print("Finetuned classification report:")

print(classification_report(
    finetuned_labels,
    finetuned_predictions,
    labels=range(len(test_dataset.classes)),
    target_names=test_dataset.classes,
    zero_division=0
))

baseline_report = classification_report(
    baseline_labels,
    baseline_predictions,
    labels=range(len(test_dataset.classes)),
    target_names=test_dataset.classes,
    zero_division=0,
    output_dict=True
)

finetuned_report = classification_report(
    finetuned_labels,
    finetuned_predictions,
    labels=range(len(test_dataset.classes)),
    target_names=test_dataset.classes,
    zero_division=0,
    output_dict=True
)

test_paths = [path for path, label in test_dataset.samples]

print(len(test_paths))
print(test_paths[:3])

results = {
    "classes": test_dataset.classes,
    "test_paths": test_paths,
    "actual_labels": baseline_labels,
    "baseline": {
        "accuracy": baseline_accuracy,
        "predictions": baseline_predictions,
        "confusion_matrix": baseline_cm.tolist(),
        "classification_report": baseline_report
    },
    "finetuned": {
        "accuracy": finetuned_accuracy,
        "predictions": finetuned_predictions,
        "confusion_matrix": finetuned_cm.tolist(),
        "classification_report": finetuned_report
    }
}

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)

with open(results_dir / "external_results.json", "w") as f:
    json.dump(results, f, indent=4)