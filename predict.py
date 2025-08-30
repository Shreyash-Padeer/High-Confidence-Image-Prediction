import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import pickle
import sys
import pandas as pd
import torch.optim as optim

model_file = sys.argv[1]
test_file = sys.argv[2]
alpha = sys.argv[3]
gamma = sys.argv[4]

NUM_CLASSES = 100
BATCH_SIZE = 32  # Set the same batch size used in training
DROPOUT_RATE =  0.3404250502466918

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class TemperatureScaling(nn.Module):
    def __init__(self, model):
        super(TemperatureScaling, self).__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 3)  # Initializing T > 1 helps if the model is overconfident

    def forward(self, inputs):
        # Get the logits from the model
        logits = self.model(inputs)
        # Apply temperature scaling
        return logits / self.temperature

    def set_temperature(self, validation_loader):
        logits_list = []
        labels_list = []
        with torch.no_grad():
            for inputs, labels in validation_loader:
                inputs = inputs.to(device)
                logits = self.model(inputs)
                logits_list.append(logits)
                labels_list.append(labels)

        logits = torch.cat(logits_list).to(device)
        labels = torch.cat(labels_list).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=2000)

        def eval():
            optimizer.zero_grad()
            loss = criterion(logits / self.temperature, labels)
            loss.backward()
            return loss

        optimizer.step(eval)

# Define a Dataset for the test set
class CustomTestDataset(torch.utils.data.Dataset):
    def __init__(self, images, transform=None):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        if self.transform:
            image = self.transform(image)
        return image, idx  # Return image and index for easy tracking

# Data transformations for test images (must match the transformations used in training)
transform_test = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((64, 64)),  # Resize to 64x64
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# Load test data
with open(test_file, 'rb') as f:
    test_data = pickle.load(f)

# Extract images from the test data
test_images = [image for image, _ in test_data]  # Assuming test_data structure: [(image, label), ...]

# Create the test dataset and loader
test_dataset = CustomTestDataset(test_images, transform=transform_test)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# Adjust conv_block and ResNet152 architecture for 64x64 input
def conv_block(in_channels, out_channels, pool=False):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), 
              nn.BatchNorm2d(out_channels), 
              nn.ReLU(inplace=True)]
    if pool: layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class ResNet152(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(ResNet152, self).__init__()
        
        self.conv1 = conv_block(in_channels, 64)
        self.conv2 = conv_block(64, 128, pool=True)
        self.res1 = nn.Sequential(conv_block(128, 128), conv_block(128, 128))
        
        self.conv3 = conv_block(128, 256, pool=True)
        self.conv4 = conv_block(256, 512, pool=True)
        self.res2 = nn.Sequential(conv_block(512, 512), conv_block(512, 512))
        
        # Adjust final pooling layers for 64x64 input size
        self.conv5 = conv_block(512, 1028, pool=True)
        self.res3 = nn.Sequential(conv_block(1028, 1028), conv_block(1028, 1028))
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Adaptive pooling to handle larger input
            nn.Flatten(), 
            nn.Dropout(DROPOUT_RATE),  
            nn.Linear(1028, num_classes)
        )
        
    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        out = self.conv5(out)
        out = self.res3(out) + out
        out = self.classifier(out)
        return out
    
    

# Define the model
model1 = ResNet152(in_channels=3, num_classes=NUM_CLASSES).to(device)
temp_model = TemperatureScaling(model1).to(device)
temp_model.load_state_dict(torch.load(model_file))
temp_model.model.eval()

results = []

non_conf_cls = [16,17,22,26,28,32,37,38,48,49,51,54,57,60,62,63,64,66,67,68,71,76,78,83,91,95]

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = temp_model(inputs)
        max_probs = torch.softmax(logits, dim=1)  
        for i in range(32):
            if max_probs[i].max().item() >= 0.98 and max_probs[i].argmax().item() not in non_conf_cls: 
                results.append((targets[i].item(),max_probs[i].argmax().item()))
            else:
                results.append((targets[i].item(),-1))
        
df = pd.DataFrame(results,columns=['ID','Predicted_label'])
df.to_csv('submission.csv',index=False)