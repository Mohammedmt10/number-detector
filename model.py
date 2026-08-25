import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torchvision.transforms import ToTensor
from torchvision import datasets

train_data = datasets.MNIST(root='./cnn_data', train=True, download=True, transform=ToTensor())
val_data = datasets.MNIST(root='./cnn_data', train=False, download=True, transform=ToTensor())

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
epochs = 5


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.image_classification = nn.Sequential(
            nn.Conv2d(1, 6, 3, 2, 2),
            nn.ReLU(),
            nn.Conv2d(6, 18, 3, 2, 2),
            nn.ReLU(),
            nn.Conv2d(18, 36, 3, 2, 2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(36 * 3 * 3, 10)
        )

    def forward(self, image):
        x = self.image_classification(image)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")



for i in range(epochs):
    train_err = []
    val_err = []
    
    for b, (X_train, Y_train) in enumerate(train_loader):
        
        X_train = X_train.to(device)
        Y_train = Y_train.to(device)
        
        optimizer.zero_grad()
        y_pred = model(X_train)
        loss = criterion(y_pred, Y_train)
        
        train_err.append(loss.data)

        loss.backward()
        optimizer.step()

        if b % 100 == 0:
            print(f"epoch : {i} Batch: {b} train_loss: {sum(train_err)/len(train_err)}")
        
        b += 1
    
    model.eval()

    with torch.no_grad():
        for b, (X_val, Y_val) in enumerate(val_loader):
            X_val = X_val.to(device)
            Y_val = Y_val.to(device)
            y_pred = model(X_val)
            loss = criterion(y_pred, Y_val)
            val_err.append(loss.data)
            if b % 100 == 0:
                print(f"epoch: {i} Batch: {b} val_loss: {sum(val_err)/len(val_err)}")

            b+= 1
