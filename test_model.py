import torch
from torchvision import transforms, models
import torch.nn as nn
from torchvision.models import ResNet50_Weights
from PIL import Image
import os
import glob
import torch.nn.functional as F

device = torch.device("cpu")
emotion_labels = ['angry','disgust','fear','happy','neutral','sad','surprise']

model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(emotion_labels))
)
model.load_state_dict(torch.load("models/emotion_model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

def test_folder(folder_path):
    print(f"Testing folder: {folder_path}")
    files = glob.glob(os.path.join(folder_path, "*.*"))[:5]
    for f in files:
        img = Image.open(f).convert("RGB")
        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            out = model(tensor)
            probs = F.softmax(out, dim=1)
            conf, pred = torch.max(probs,1)
            emotion = emotion_labels[pred.item()]
            print(f"File: {os.path.basename(f)} -> {emotion} ({conf.item():.2f})")

test_folder("dataset/train/sad")
test_folder("dataset/test/sad")
