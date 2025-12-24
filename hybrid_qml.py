"""
Hybrid Quantum-Classical Machine Learning
Binary Classification on Iris Dataset
CPU-only, fully local execution

Requirements:
- pennylane
- torch
- scikit-learn
- matplotlib (optional)

Run:
python hybrid_qml.py
"""

import pennylane as qml
import torch
import torch.nn as nn
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ---------------------------
# 1. Reproducibility
# ---------------------------
np.random.seed(42)
torch.manual_seed(42)

# ---------------------------
# 2. Load & Prepare Dataset
# ---------------------------
iris = load_iris()
X = iris.data
y = iris.target

# Binary classification: class 0 vs 1
mask = y < 2
X = X[mask]
y = y[mask]

# Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to torch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test  = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# ---------------------------
# 3. Quantum Circuit
# ---------------------------
n_qubits = 4
n_layers = 1

dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # Data encoding
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)

    # Variational layers
    for l in range(n_layers):
        for i in range(n_qubits):
            qml.Rot(*weights[l, i], wires=i)

        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# ---------------------------
# 4. Hybrid Model
# ---------------------------
class HybridQNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.q_weights = nn.Parameter(
            0.01 * torch.randn(n_layers, n_qubits, 3)
        )

        self.fc = nn.Linear(n_qubits, 1)

    def forward(self, x):
        q_outputs = []

        for i in range(x.shape[0]):
            q_out = quantum_circuit(x[i], self.q_weights)
            q_outputs.append(torch.stack(q_out))


        q_outputs = torch.stack(q_outputs).float()
        return torch.sigmoid(self.fc(q_outputs))

# ---------------------------
# 5. Training Setup
# ---------------------------
model = HybridQNN()
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

# ---------------------------
# 6. Training Loop
# ---------------------------
epochs = 40

print("\nTraining Hybrid Quantum-Classical Model\n")

for epoch in range(epochs):
    optimizer.zero_grad()

    predictions = model(X_train)
    loss = criterion(predictions, y_train)

    loss.backward()
    optimizer.step()

    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d} | Loss: {loss.item():.4f}")

# ---------------------------
# 7. Evaluation
# ---------------------------
with torch.no_grad():
    test_preds = model(X_test)
    predicted_classes = (test_preds > 0.5).float()
    accuracy = (predicted_classes == y_test).sum() / y_test.size(0)

print("\nTest Accuracy:", f"{accuracy.item() * 100:.2f}%")

# ---------------------------
# 8. Gradient Diagnostics (Vanishing Gradient Check)
# ---------------------------
grad_norm = model.q_weights.grad.norm().item()
print("Quantum Gradient Norm:", grad_norm)

print("\nDone.")
