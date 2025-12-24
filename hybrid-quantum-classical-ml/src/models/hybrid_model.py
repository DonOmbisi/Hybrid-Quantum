import torch
import torch.nn as nn
import pennylane as qml
from src.quantum.circuits import variational_circuit
from src.quantum.devices import local_device

class HybridQNN(nn.Module):
    def __init__(self, n_qubits=4, n_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        dev = local_device(n_qubits)
        self.q_weights = nn.Parameter(
            0.01 * torch.randn(n_layers, n_qubits, 2)
        )

        circuit = variational_circuit(n_qubits, n_layers)
        self.qnode = qml.QNode(circuit, dev, interface="torch")

        self.fc = nn.Linear(n_qubits, 1)

    def forward(self, x):
        q_outs = []
        for i in range(x.shape[0]):
            q = self.qnode(x[i], self.q_weights)
            q_outs.append(torch.stack(q))
        q_outs = torch.stack(q_outs).float()
        return torch.sigmoid(self.fc(q_outs))