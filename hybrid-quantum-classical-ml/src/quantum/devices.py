import pennylane as qml

def local_device(n_qubits):
    return qml.device("default.qubit", wires=n_qubits)

def ibm_hardware_device(n_qubits, backend):
    return qml.device(
        "qiskit.runtime",
        wires=n_qubits,
        backend=backend,
        shots=2048
    )
