import json

with open("results/test_results.json", "r") as f:
    test_results = json.load(f)

classes = test_results["classes"]
paths = test_results["test_paths"]
actual = test_results["actual_labels"]
baseline = test_results["baseline"]["predictions"]
finetuned = test_results["finetuned"]["predictions"]

print("Baseline Errors----")
for path, true_label, prediction in zip(paths, actual, baseline):
    if true_label != prediction:
        print(path)
        print(f"Actual: {classes[true_label]}")
        print(f"Predicted: {classes[prediction]}")
        print()

print("Finetuned Errors-----")
for path, true_label, prediction in zip(paths, actual, finetuned):
    if true_label != prediction:
        print(path)
        print(f"Actual: {classes[true_label]}")
        print(f"Predicted: {classes[prediction]}")
        print()