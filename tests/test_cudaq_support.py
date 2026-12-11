import sys
from types import SimpleNamespace
import pytest

from qmap.problemRunner import CudaqBackendConfig, ProblemRunner
from qmap.problems.BV import BV
from qmap.problems.Grovers import Grovers
from qmap.problems.QFT import QuantFT
from qmap.problems.QPE import QPE
from qmap.problems.RNG import RNG


def _make_fake_cudaq(available_targets, num_gpus=4, num_qpus=4):
    calls = []

    class FakeTarget:
        def __init__(self, name):
            self.name = name

        def num_qpus(self):
            return num_qpus

    def has_target(name):
        return name in available_targets

    def set_target(name, **kwargs):
        calls.append((name, kwargs))

    def get_target():
        return FakeTarget(calls[-1][0] if calls else "qpp-cpu")

    def get_targets():
        return [FakeTarget(t) for t in available_targets]

    fake = SimpleNamespace(
        has_target=has_target,
        set_target=set_target,
        get_target=get_target,
        get_targets=get_targets,
        num_available_gpus=lambda: num_gpus,
        _calls=calls,
    )
    return fake


def test_setup_cudaq_single_gpu(monkeypatch):
    fake_cudaq = _make_fake_cudaq({"nvidia", "qpp-cpu"}, num_gpus=1, num_qpus=1)
    monkeypatch.setitem(sys.modules, "cudaq", fake_cudaq)

    runner = ProblemRunner()
    cfg, sampler, name, b_type = runner.setUpCUDAQ("single-gpu", precision="fp32")

    assert sampler is None
    assert b_type == "CUDAQ"
    assert isinstance(cfg, CudaqBackendConfig)
    assert cfg.target == "nvidia"
    assert cfg.gpu_mode == "single"
    assert cfg.precision == "fp32"
    assert cfg.option == "fp32"
    assert cfg.num_gpus == 1
    assert cfg.num_qubits == 32
    assert fake_cudaq._calls == [("nvidia", {"option": "fp32"})]
    assert name == "single-gpu_fp32"


def test_setup_cudaq_multi_gpu_mgpu_alias(monkeypatch):
    fake_cudaq = _make_fake_cudaq({"nvidia", "qpp-cpu"}, num_gpus=4, num_qpus=1)
    monkeypatch.setitem(sys.modules, "cudaq", fake_cudaq)

    runner = ProblemRunner()
    cfg, sampler, name, b_type = runner.setUpCUDAQ("multi-gpu", precision="fp64")

    assert sampler is None
    assert b_type == "CUDAQ"
    assert cfg.target == "nvidia"
    assert cfg.gpu_mode == "mgpu"
    assert cfg.precision == "fp64"
    assert cfg.option == "mgpu,fp64"
    assert cfg.num_gpus == 4
    assert cfg.num_qubits == 38
    assert fake_cudaq._calls == [("nvidia", {"option": "mgpu,fp64"})]


def test_setup_cudaq_nvidia_mgpu_native_target(monkeypatch):
    fake_cudaq = _make_fake_cudaq({"nvidia", "nvidia-mgpu", "qpp-cpu"}, num_gpus=8, num_qpus=1)
    monkeypatch.setitem(sys.modules, "cudaq", fake_cudaq)

    runner = ProblemRunner()
    cfg, _, _, _ = runner.setUpCUDAQ("nvidia-mgpu")

    assert cfg.target == "nvidia-mgpu"
    assert cfg.gpu_mode == "mgpu"
    assert cfg.option is None
    assert fake_cudaq._calls == [("nvidia-mgpu", {})]


def test_setup_cudaq_mqpu_mode(monkeypatch):
    fake_cudaq = _make_fake_cudaq({"nvidia", "qpp-cpu"}, num_gpus=4, num_qpus=4)
    monkeypatch.setitem(sys.modules, "cudaq", fake_cudaq)

    runner = ProblemRunner()
    cfg, _, _, _ = runner.setUpCUDAQ("nvidia", gpu_mode="mqpu", max_qubits=30)

    assert cfg.target == "nvidia"
    assert cfg.gpu_mode == "mqpu"
    assert cfg.option == "mqpu"
    assert cfg.num_qpus == 4
    assert cfg.num_qubits == 30
    assert fake_cudaq._calls == [("nvidia", {"option": "mqpu"})]


def test_setup_cudaq_unavailable_target_raises(monkeypatch):
    fake_cudaq = _make_fake_cudaq({"qpp-cpu"}, num_gpus=0, num_qpus=1)
    monkeypatch.setitem(sys.modules, "cudaq", fake_cudaq)

    runner = ProblemRunner()
    with pytest.raises(RuntimeError, match="not available"):
        runner.setUpCUDAQ("nvidia")


def test_setup_cudaq_invalid_options_raise(monkeypatch):
    fake_cudaq = _make_fake_cudaq({"nvidia", "qpp-cpu"})
    monkeypatch.setitem(sys.modules, "cudaq", fake_cudaq)

    runner = ProblemRunner()
    with pytest.raises(ValueError, match="gpu_mode"):
        runner.setUpCUDAQ("nvidia", gpu_mode="invalid")
    with pytest.raises(ValueError, match="precision"):
        runner.setUpCUDAQ("nvidia", precision="fp16")


@pytest.mark.parametrize(
    "problem_cls, qubits",
    [
        (RNG, 3),
        (BV, 4),
        (QuantFT, 3),
        (QPE, 4),
        (Grovers, 3),
    ],
)
def test_cudaq_problem_execution_on_cpu_sim(problem_cls, qubits):
    cudaq = pytest.importorskip("cudaq")
    assert cudaq is not None

    runner = ProblemRunner()
    backend_cfg, sampler, _, backend_type = runner.setUpCUDAQ("qpp-cpu")
    problem = problem_cls()

    counts, data, rt_ms, qpu_ms, created_time, end_time, job_id, calib_data = problem.run(
        qubits, 64, backend_cfg, sampler, backend_type
    )

    assert isinstance(counts, dict)
    assert sum(counts.values()) == 64
    assert isinstance(data, str)
    assert float(rt_ms) >= 0.0
    assert float(qpu_ms) >= 0.0
    assert created_time != "N/A"
    assert end_time != "N/A"
    assert job_id.startswith("cudaq-qpp-cpu-")
    assert calib_data["target"] == "qpp-cpu"
