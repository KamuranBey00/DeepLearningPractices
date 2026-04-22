import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch 
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T 
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_data_loaders(batch_size = 64):
    my_transforms = T.Compose([
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])
    
    train_set = torchvision.datasets.MNIST(root = "./data", train = True, download = True,
                                           transform = my_transforms)
    test_set = torchvision.datasets.MNIST(root = "./data", train = False, download = True,
                                          transform = my_transforms)
    
    train_loader = torch.utils.data.DataLoader(train_set, batch_size = batch_size, shuffle = True)    
    test_loader = torch.utils.data.DataLoader(test_set, batch_size = batch_size, shuffle = False)    
    
    return train_loader, test_loader

# train_loader, test_loader = get_data_loaders()

def visualize_samples(loader, n):
    images, labels = next(iter(loader))
    fig, axes = plt.subplots(1, n, figsize = (10, 5)) 
    
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap = "gray")
        axes[i].set_title(f"Label: {labels[i].item()}")
        axes[i].axis("off")
    plt.show()

# visualize_samples(train_loader, 14)

# %%

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        
        self.flatten = nn.Flatten()
        
        self.fc1 = nn.Linear(28*28, 128)
        
        self.relu = nn.ReLU()
        
        self.fc2 = nn.Linear(128,64)
        
        self.fc3 = nn.Linear(64, 10)
    def forward(self , x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        
        return x
    

# model = NeuralNetwork().to(device)

define_loss_and_optimizer = lambda model: (
    nn.CrossEntropyLoss(),
    optim.Adam(model.parameters(), lr = 0.001),
    
    )
# criterion, optimizer = define_loss_and_optimizer(model)


# %%
def train_model(model, train_loader, criterion, optimizer, epochs = 10):
    model.train()
    train_losses = []
    
    for epoch in range(epochs):
        total_loss = 0
        for images,labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            predictions = model(images)
            loss = criterion(predictions,labels)
            loss.backward()
            optimizer.step()
            
            total_loss = total_loss + loss.item()
            
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss: .3f}")
    
    plt.figure()
    plt.plot(range(1, epochs + 1), train_losses, marker = "o", linestyle = "-", label ="Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.show()

# train_model(model, train_loader, criterion, optimizer, epochs = 5)
#%%

def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images)
            _, predicted = torch.max(predictions, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Test Accuracy {100*correct/total: 3.f }%")

# test_model(model,test_loader)

#%%

if __name__ == "__main__":
    
    train_loader, test_loader = get_data_loaders()
    visualize_samples(train_loader, 5)
    model = NeuralNetwork().to(device)
    criterion, optimizer = define_loss_and_optimizer(model) 
    train_model(model, train_loader, criterion, optimizer)
    test_model(model, test_loader)
    
































            
            
            
            
            
            
            













