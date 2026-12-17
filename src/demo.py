import torch
from torch import nn
from torchvision import models, transforms
import gradio as gr

classes = ["american", "delta", "jetblue", "southwest", "united"]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# prepares image for model
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


model = models.resnet18(
        weights=None
    )

model.fc = nn.Linear(model.fc.in_features, len(classes))

# loads fine-tuned model
model.load_state_dict(
    torch.load(
        "models/finetuned_best.pth",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)

model.eval()

print("Fine-tuned model loaded successfully")

def predict(image):
    image = image.convert("RGB")
    image = eval_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)

        # turns outputs into probabilities
        probabilities = torch.softmax(outputs, dim=1)
    
    probabilities = probabilities.squeeze(0).cpu().tolist()
    
    return dict(zip(classes, probabilities))

# creates demo interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5),
    title="Airline Classifier",
    description= "Can we tell what airline that is?"
)

if __name__ == "__main__":
    demo.launch()