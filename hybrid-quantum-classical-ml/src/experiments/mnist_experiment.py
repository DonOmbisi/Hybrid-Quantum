import torch
from torchvision import datasets, transforms
from src.models.hybrid_model import HybridQNN

transform = transforms.Compose([
    transforms.Resize((2,2)),
    transforms.ToTensor(),
])

train_data = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)

X = train_data.data[:200].view(200, -1).float() / 255.0
y = (train_data.targets[:200] < 5).float().unsqueeze(1)

model = HybridQNN()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = torch.nn.BCELoss()

for epoch in range(30):
    opt.zero_grad()
    preds = model(X)
    loss = loss_fn(preds, y)
    loss.backward()
    opt.step()
    if epoch % 5 == 0:
        print(f"Epoch {epoch} | Loss {loss.item():.4f}")

print("Final Accuracy:", ((preds > 0.5) == y).float().mean().item())