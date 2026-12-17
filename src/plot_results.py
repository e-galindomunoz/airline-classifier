import json
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np


# loads saved training results 
with open("results/baseline_history.json", "r") as f:
    baseline_history = json.load(f)

with open("results/finetuned_history.json", "r") as f:
    finetuned_history = json.load(f)

with open("results/test_results.json", "r") as f:
    test_results = json.load(f)

baseline_epochs = [entry["epoch"] for entry in baseline_history]
baseline_train_acc = [
    entry["train_accuracy"] * 100
    for entry in baseline_history
]
baseline_val_acc = [
    entry["val_accuracy"] * 100
    for entry in baseline_history
]

finetuned_epochs = [entry["epoch"] for entry in finetuned_history]
finetuned_train_acc = [
    entry["train_accuracy"] * 100
    for entry in finetuned_history
]
finetuned_val_acc = [
    entry["val_accuracy"] * 100
    for entry in finetuned_history
]

#baseline plot for accuracy
plt.figure(figsize=(8, 5))

plt.plot(baseline_epochs, baseline_train_acc, label="Training", marker="o")
plt.plot(baseline_epochs, baseline_val_acc, label="Validation", marker="o")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Baseline Model Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(baseline_epochs)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("results/baseline_accuracy.png", dpi=300)
plt.close()

#finetuned plot for accuracy
plt.figure(figsize=(8, 5))

plt.plot(finetuned_epochs, finetuned_train_acc, label="Training", marker="o")
plt.plot(finetuned_epochs, finetuned_val_acc, label="Validation", marker="o")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Finetuned Model Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(finetuned_epochs)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("results/finetuned_accuracy.png", dpi=300)
plt.close()

baseline_train_loss = [
    entry["train_loss"]
        for entry in baseline_history
]
baseline_val_loss = [
    entry["val_loss"]
        for entry in baseline_history
]
finetuned_train_loss = [
    entry["train_loss"]
        for entry in finetuned_history
]
finetuned_val_loss = [
    entry["val_loss"]
        for entry in finetuned_history
]

#baseline loss plot
plt.figure(figsize=(8, 5))

plt.plot(baseline_epochs, baseline_train_loss, label="Training", marker="o")
plt.plot(baseline_epochs, baseline_val_loss, label="Validation", marker="o")

plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Baseline Model Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(baseline_epochs)
plt.tight_layout()

plt.savefig("results/baseline_loss.png", dpi=300)
plt.close()

#finetuned loss plot
plt.figure(figsize=(8, 5))

plt.plot(finetuned_epochs, finetuned_train_loss, label="Training", marker="o")
plt.plot(finetuned_epochs, finetuned_val_loss, label="Validation", marker="o")

plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Finetuned Model Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(finetuned_epochs)
plt.tight_layout()

plt.savefig("results/finetuned_loss.png", dpi=300)
plt.close()

#baseline confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=np.array(test_results["baseline"]["confusion_matrix"]),
    display_labels=test_results["classes"]
)

display.plot(ax=ax, cmap="Blues", xticks_rotation=45)
display.im_.set_clim(0, 22)

plt.title("Baseline Confusion Matrix")
plt.tight_layout()
plt.savefig("results/baseline_confusion_matrix.png", dpi=300)
plt.close()

#finetuned confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=np.array(test_results["finetuned"]["confusion_matrix"]),
    display_labels=test_results["classes"]
)

display.plot(ax=ax, cmap="Blues", xticks_rotation=45)
display.im_.set_clim(0, 22)

plt.title("Finetuned Confusion Matrix")
plt.tight_layout()
plt.savefig("results/finetuned_confusion_matrix.png", dpi=300)
plt.close()

#f1 scores for each airline
classes = test_results["classes"]

baseline_f1 = [
    test_results["baseline"]["classification_report"][airline]["f1-score"]
    for airline in classes
]

finetuned_f1 = [
    test_results["finetuned"]["classification_report"][airline]["f1-score"]
    for airline in classes
]

x = np.arange(len(classes))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, baseline_f1, width, label="Baseline")
plt.bar(x + width/2, finetuned_f1, width, label="Fine-tuned")

plt.xlabel("Airline")
plt.ylabel("F1-Score")
plt.title("Per-Class F1-Score Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.xticks(x, classes)
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig("results/f1_comparison.png", dpi=300)
plt.close()