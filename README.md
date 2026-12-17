# airline-classifier
Airline livery recognition using deep learning and transfer learning

## Project Overview

This project takes images of planes and uses a classifier with 5 output classes representing the 5 major airlines of the United States- American Airlines, Delta Air Lines, JetBlue Airways, Southwest Airlines, and United Airlines to classify them. I am investigating whether fine-tuning a pretrained ResNet18 model can improve identifying an airline, over just training the final classifier layer. More generally, this project investigates whether that classifying translates when applied to independently collected images.

## Dataset

I started with 1,250 photographs that I collected from Wikimedia Commons, at 250 images per airline. From that, I retained only 927 images after I manually curated a usable set from the initial collection of images. I made an approximate 80/10/10 split for training, validation, and testing. I separately used a set of 23 of my own personal images for a supplemental evaluation of the models' accuracy. I've included a CSV manifest that documents the Wikimedia images, alongside their splits, but the actual images are not included in the repository. 

Criteria for the images:
- Only aircraft from the main airline, not any of its regional counterparts (American Eagle, Delta Connection, etc)
- The liveries on the aircraft must be recognizeable, whether they are standard, historical, or special liveries
- There should be different viewing angles, lighting, aircraft types, and backgrounds
- No duplicates, blurry aircraft, unrecognizable aircraft, wrong airlines, or illustrations of aircraft 

## Model Architecture

I used ResNet18 with its pretrained ImageNet weights. I took the final layer, and replaced it with 5 output classes which were the airlines. The baseline model froze the ResNet18 model and only trained the final classifier. The fine-tuned model started from the best checkpoint that was saved from the baseline model. I then unfroze layer4 to allow its more complex visual features to adapt to the airline classification, and trained layer4 and the image classifier I added.  

## Experiment Results

The baseline model recorded a best validation accuracy of 86.96%, while the fine-tuned model recorded 92.39%. The fine-tuned model during testing achieved an accuracy of 87.37%, which was higher than the baseline model's 71.58%. When I evaluated the accuracy of both models using my own personal images, however, the fine-tuned model achieved an accuracy of 43.48%, which was worse than the baseline model's 56.52%. 

## Installation

```bash
git clone https://github.com/e-galindomunoz/airline-classifier.git
cd airline-classifier
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

These commands are for macOS- Python 3.11 and Git are required. 

## How to run the demo

```bash
python src/demo.py
```
These commands are for macOS-

The checkpoints for both trained models are included in the models/ directory. The demo utilizes the fine-tuned model. Once you run the command, you will see a URL be provided that you can then open, and you will be allowed to upload an image and classify it.  

## How to reproduce the experiments

The images used in these experiments are not included in the repository, however, there is a file called dataset_manifest.csv, which contains the filenames, airlines, the splits it had assigned, and the Wikimedia source links so you may download them. These links will also contain the licensing and attribution information for these images. 
The directory structure should be as follows:

```bash
data/
└── processed/
    ├── train/
    ├── val/
    └── test/
```

Within each split, there are 5 folders for the airlines: american, delta, jetblue, southwest, and united. You must preserve the original filenames shown in the manifest.
Once you have a reconstructed dataset, you can run the following commands to recreate the training and evaluation processes-

```bash
python src/train.py
python src/finetune.py
python src/evaluate.py
python src/plot_results.py
python src/analyze_errors.py
```

I have also not included my own personal images in this repository, but I have included the results from that evaluation; you may find that in results/external_results.json.

## Repository Structure

```text
airline-classifier/
├── src/                  # scripts used in the project
├── models/               # trained model checkpoints
├── results/              # results and plots from evaluation
├── dataset_manifest.csv  # dataset information and source links
├── requirements.txt      # python dependencies
├── .gitignore
└── README.md
```

## Limitations

There are 3 major limitations to consider for this project. The first is that the dataset is only 927 images across the 5 airlines, which is relatively small. The second is my own external set of only 23 images- this makes it hard to conclude anything major on how well these models can generalize. The last major limitation to account for is that I did discover 3 images during error analysis in the test set, despite manually curating them, that did not meet the criteria I set. Aside from this, there were certain angles and distance factors in some images that made classifying harder.

## References and Resources

- [Wikimedia Commons](https://commons.wikimedia.org/)
- [Wikimedia Commons API](https://commons.wikimedia.org/w/api.php)
- [PyTorch](https://pytorch.org/)
- [Torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [Scikit-learn Evaluation Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Classification Report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
- [Confusion Matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
- [Confusion Matrix Display](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html)
- [Gradio](https://www.gradio.app/docs)
- [Matplotlib](https://matplotlib.org/stable/)