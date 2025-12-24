import pennylane as qml
from pennylane import numpy as np

def variational_circuit(n_qubits, n_layers):
    def circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(inputs[i], wires=i)
        for l in range(n_layers):
            for i in range(n_qubits):
                qml.RX(weights[l, i, 0], wires=i)
                qml.RZ(weights[l, i, 1], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i+1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    return circuit