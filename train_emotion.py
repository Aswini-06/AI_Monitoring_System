import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torchvision.models import ResNet50_Weights
from torch.utils.data import DataLoader
from collections import Counter
import os

# -------------------------
# SETTINGS
# -------------------------
batch_size = 32
epochs = 30
patience = 8
num_classes = 7
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# -------------------------
# TRANSFORMS
# -------------------------
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.RandomAffine(10, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------
# LOAD DATASET
# -------------------------
train_data = datasets.ImageFolder("dataset/train", transform=train_transform)
test_data = datasets.ImageFolder("dataset/test", transform=test_transform)

# 🔥 FIX: Windows freeze issue
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=batch_size, num_workers=0)

print("Classes:", train_data.classes)

# -------------------------
# CLASS WEIGHTS
# -------------------------
targets = train_data.targets
class_counts = Counter(targets)

total_samples = sum(class_counts.values())
class_weights = [total_samples / class_counts[i] for i in range(num_classes)]
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

print("Class Weights:", class_weights)

# -------------------------
# MODEL
# -------------------------
model = models.resnet50(weights=ResNet50_Weights.DEFAULT)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# 🔥 Unfreeze layer2 + layer3 + layer4
for param in model.layer2.parameters():
    param.requires_grad = True
for param in model.layer3.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

# 🔥 Dropout added
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, num_classes)
)

model = model.to(device)

# -------------------------
# RESUME TRAINING (SAFE)
# -------------------------
model_path = "models/emotion_model.pth"

if os.path.exists(model_path):
    try:
        model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
        print("⚠️ Loaded partially (structure updated)")
    except:
        print("⚠️ Old model incompatible, starting fresh")

# -------------------------
# LOSS & OPTIMIZER
# -------------------------
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.00002
)

scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# -------------------------
# EARLY STOPPING
# -------------------------
best_accuracy = 0
epochs_no_improve = 0

print("🚀 Starting training...")

# -------------------------
# TRAINING LOOP
# -------------------------
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    scheduler.step()

    print(f"\nEpoch [{epoch+1}/{epochs}] | Loss: {total_loss:.4f}")

    # -------------------------
    # VALIDATION
    # -------------------------
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Validation Accuracy: {accuracy:.2f}%")

    # -------------------------
    # EARLY STOPPING
    # -------------------------
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        epochs_no_improve = 0

        torch.save(model.state_dict(), model_path)
        print("✅ Best model saved!")

    else:
        epochs_no_improve += 1
        print(f"No improvement for {epochs_no_improve} epoch(s)")

    if epochs_no_improve >= patience:
        print("\n🛑 Early stopping triggered!")
        break

# -------------------------
# FINAL RESULT
# -------------------------
print(f"\n🔥 Best Accuracy Achieved: {best_accuracy:.2f}%")
print("✅ Training Complete!")