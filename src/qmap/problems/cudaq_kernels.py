# src/qmap/problems/cudaq_kernels.py
import math
import cudaq


@cudaq.kernel
def rng_kernel(num_qubits: int):
    q = cudaq.qvector(num_qubits)
    h(q)
    mz(q)


@cudaq.kernel
def bv_kernel(num_qubits: int, secret_bits: list[int]):
    q = cudaq.qvector(num_qubits)
    n_data = num_qubits - 1
    x(q[n_data])
    for i in range(num_qubits):
        h(q[i])
    for i in range(n_data):
        if secret_bits[i] == 1:
            x.ctrl(q[i], q[n_data])
    for i in range(n_data):
        h(q[i])
    for i in range(n_data):
        mz(q[i])


@cudaq.kernel
def qft_kernel(num_qubits: int):
    q = cudaq.qvector(num_qubits)
    for i in range(num_qubits):
        h(q[i])
        for j in range(i + 1, num_qubits):
            angle = math.pi / (2.0 ** (j - i))
            r1.ctrl(angle, q[j], q[i])
    for i in range(num_qubits // 2):
        swap(q[i], q[num_qubits - 1 - i])
    mz(q)


@cudaq.kernel
def qpe_kernel(num_qubits: int, theta: float):
    q = cudaq.qvector(num_qubits)
    n_est = num_qubits - 1
    x(q[n_est])
    for i in range(n_est):
        h(q[i])
    for i in range(n_est):
        repetitions = 2 ** i
        angle = theta * repetitions
        r1.ctrl(angle, q[i], q[n_est])
    for i in range(n_est // 2):
        swap(q[i], q[n_est - 1 - i])
    for j in range(n_est):
        for k in range(j):
            r1.ctrl(-math.pi / (2.0 ** (j - k)), q[k], q[j])
        h(q[j])
    for i in range(n_est):
        mz(q[i])


@cudaq.kernel
def grover_oracle(q: cudaq.qview, target_bits: list[int]):
    n = len(target_bits)
    for i in range(n):
        if target_bits[i] == 0:
            x(q[i])
    if n == 1:
        z(q[0])
    else:
        z.ctrl(q[0 : n - 1], q[n - 1])
    for i in range(n):
        if target_bits[i] == 0:
            x(q[i])


@cudaq.kernel
def grover_diffuser(q: cudaq.qview, n: int):
    for i in range(n):
        h(q[i])
        x(q[i])
    if n == 1:
        z(q[0])
    else:
        z.ctrl(q[0 : n - 1], q[n - 1])
    for i in range(n):
        x(q[i])
        h(q[i])


@cudaq.kernel
def grover_kernel(num_qubits: int, target_bits: list[int], iterations: int):
    q = cudaq.qvector(num_qubits)
    h(q)
    for _ in range(iterations):
        grover_oracle(q, target_bits)
        grover_diffuser(q, num_qubits)
    mz(q)
