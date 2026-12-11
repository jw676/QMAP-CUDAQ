# src/qmap/problems/BV.py
from .ProblemBase import ProblemBase
from random import randint

class BV(ProblemBase):
    '''An implementation of the Bernstein-Vazirani algorithm. Child of abstract class ProblemBase.'''
    
    def __init__(self):
        """
        Initializes the Bernstein-Vazirani algorithm with preset name and description.

        Notes:
            Overrides the abstract `__init__` from `ProblemBase`.
        """
        name = "Bernstein-Vazirani"
        desc = "Guesses a secret number"
        super().__init__(name, desc)
    
    def makeCirc(self, qubits):
        """
        Create a Bernstein-Vazirani algorithm circuit with the specified number of qubits.

        Args:
            qubits (int): The number of qubits to use in the circuit.

        Returns:
            tuple[QuantumCircuit, str]: The constructed quantum circuit and
            a string revealing the secret number encoded in the circuit.

        Notes:
            This method overrides the abstract `makeCirc` method in `ProblemBase`.
        """
        from qiskit import QuantumCircuit

        cbits = qubits - 1

        # Create secret string
        sNum = bin(randint(0, 2**cbits - 1))[2:].zfill(cbits)

        # Construct circuit 
        # Note: there is 1 ancilla qubit to consider in qubit count
        qc = QuantumCircuit(qubits, cbits)
        
        # Flip ancilla (last qubit)
        qc.x(cbits) 
        qc.barrier()

        # Apply Hadamard gates before the oracle
        qc.h(range(qubits))
        qc.barrier()

        # Apply the oracle
        for ii, yesno in enumerate(reversed(sNum)):
            if yesno == '1':
                qc.cx(ii, len(sNum))

        qc.barrier()

        # Apply Hadamard gates after the oracle
        qc.h(range(cbits))

        qc.barrier()

        # Measure
        qc.measure(range(cbits), range(cbits))

        return qc, "Secret number: " + str(sNum)

    def makeCudaqKernel(self, qubits):
        """Create a CUDA-Q Bernstein-Vazirani kernel with the specified number of qubits."""
        if qubits < 2:
            raise ValueError(f"BV requires at least 2 qubits (data + ancilla), got {qubits}")
        from .cudaq_kernels import bv_kernel

        cbits = qubits - 1
        sNum = bin(randint(0, 2**cbits - 1))[2:].zfill(cbits)
        secret_bits = [int(b) for b in sNum]
        return bv_kernel, (qubits, secret_bits), "Secret number: " + str(sNum)
        