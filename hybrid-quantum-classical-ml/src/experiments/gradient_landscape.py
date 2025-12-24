import torch
import matplotlib.pyplot as plt
from src.models.hybrid_model import HybridQNN

model = HybridQNN()
X = torch.rand(10,4)
y = torch.ones(10,1)

loss_fn = torch.nn.BCELoss()

losses = []
for val in torch.linspace(-2,2,50):
    model.q_weights.data.fill_(val)
    preds = model(X)
    loss = loss_fn(preds, y)
    losses.append(loss.item())

plt.plot(losses)
plt.title("Quantum Weight Loss Landscape")
plt.show()