import torch
from src.models.hybrid_model import HybridQNN

X = torch.linspace(0, 3.14, 50).unsqueeze(1)
y = torch.sin(X)

model = HybridQNN(n_qubits=1)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = torch.nn.MSELoss()

for epoch in range(200):
    opt.zero_grad()
    preds = model(X)
    loss = loss_fn(preds, y)
    loss.backward()
    opt.step()

print("Regression loss:", loss.item())