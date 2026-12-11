# src/qmap/ProblemRunner.py
import datetime, time, os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Tuple, NamedTuple, Any
from .problems.ProblemBase import ProblemBase

if TYPE_CHECKING:
    from qiskit.providers.backend import BackendV2


@dataclass(frozen=True)
class CudaqBackendConfig:
    """Configuration metadata for a CUDA-Q simulated or hardware backend."""
    target: str
    option: Optional[str] = None
    gpu_mode: Optional[str] = None
    precision: Optional[str] = None
    num_gpus: int = 0
    num_qpus: int = 1
    max_qubits: int = 30
    extra_options: dict = field(default_factory=dict)

    @property
    def num_qubits(self) -> int:
        return self.max_qubits

# # Vendor Modules
# from iqm.iqm_client import IQMClient
# from iqm.qiskit_iqm import IQMBackend
# from qiskit_ibm_runtime import QiskitRuntimeService, Sampler, fake_provider
# import qnexus as qnx
# import qiskit_ionq

class ProblemConfig(NamedTuple):
    """Container to replace index-based arrays with a research-grade configuration object."""
    instance: ProblemBase
    reps: int
    min_q: int
    max_q: int
    q_step: int
    min_s: int
    max_s: int
    s_step: int
    nickname: Optional[str]

class ProblemRunner(): 
    """Class that runs QMAP Problems with atomic data persistence."""

    def __init__(self) -> None:
        self.problemArr = []

    def addProblem(self, problem: ProblemBase, **cfg) -> None:
        """
        Adds a problem using keyword arguments from config.yml.
        Defaults are applied via .get() if specific keys are missing.
        """
        if not isinstance(problem, ProblemBase):
            raise TypeError(f"Problem must be instance of ProblemBase, got {type(problem).__name__}")

        # Map dictionary keys from YAML/main.py to the NamedTuple
        config = ProblemConfig(
            instance=problem,
            reps=cfg.get('reps', 3),
            min_q=cfg.get('minQubits', 2),
            max_q=cfg.get('maxQubits', 8),
            q_step=cfg.get('qubitStep', 2),
            min_s=cfg.get('minShots', 1024),
            max_s=cfg.get('maxShots', 1024),
            s_step=cfg.get('shotStep', 0),
            nickname=cfg.get('nickname')
        )
        self.problemArr.append(config)

    def runProblemSet(self, backend, sampler, name, backendType) -> None:
        """
        Runs the batch of problems and appends results to CSV immediately.
        """
        import pandas as pd

        # HPC-friendly pathing: project_root/results/
        BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        DIR = os.path.join(BASE_DIR, "results")

        if not os.path.isdir(DIR): 
            os.makedirs(DIR)

        now = datetime.datetime.now()
        date_str = now.strftime("%Y-%m-%d_%H:%M:%S")
        filename = f"{name}_{date_str}.csv"
        filepath = os.path.join(DIR, filename)

        # 1. Initialize the file with the custom metadata block
        with open(filepath, 'w') as f:
            f.write(f"Time started: {now}\n")
            f.write(f"Vendor: {backendType}\n")
            f.write(f"Backend: {name}\n\n")

        # 2. Force the Pandas column headers to write ONCE before the loop starts
        headers = [
            'problem', 'num_qubits', 'shots', 'job_id', 
            'created_time', 'end_time', 'time_RT_ms', 
            'time_QPU_ms', 'results', 'metadata', 'error_data'
        ]
        pd.DataFrame(columns=headers).to_csv(filepath, mode='a', index=False, header=True)

        # Vendor-specific qubit capacity checks
        if backendType == "Quantinuum":
            import qnexus as qnx
            qnx.login()
            project = qnx.projects.get_or_create(name="QMAP")
            qnx.context.set_active_project(project)
            device_name = backend.device_name
            max_hw_qubits = 32 if "H2" in device_name else 20
        else:
            try:
                max_hw_qubits = backend.num_qubits
            except AttributeError:
                # Fallback for IonQ or older V1 backends
                max_hw_qubits = backend.configuration().n_qubits              

        for p_cfg in self.problemArr:
            # Ensure range step is never 0
            q_step = p_cfg.q_step if p_cfg.q_step > 0 else 1

            print(f"Executing: {p_cfg.instance.name} ({p_cfg.nickname or 'no nickname'})")

            for q in range(p_cfg.min_q, p_cfg.max_q + 1, q_step):
                if q > max_hw_qubits:
                    print(f"Skipping {q}q: Exceeds capacity ({max_hw_qubits}).")
                    continue

                # Ensure shot step is never 0
                s_step = 1 if p_cfg.s_step == 0 else p_cfg.s_step

                for shot in range(p_cfg.min_s, p_cfg.max_s + 1, s_step):
                    for rep in range(p_cfg.reps):
                        print(f"  => Qubits: {q}, Shots: {shot}, Rep: {rep}")
                        try:
                            res, p_data, time_RT_ms, time_QPU_ms, cTime, eTime, jID, calib = p_cfg.instance.run(
                                q, shot, backend, sampler, backendType
                            )

                            row = {
                                'problem': p_cfg.nickname or p_cfg.instance.name,
                                'num_qubits': q,
                                'shots': shot,
                                'job_id': jID,
                                'created_time': cTime,
                                'end_time': eTime,
                                'time_RT_ms': time_RT_ms,       # Wall-clock round trip
                                'time_QPU_ms': time_QPU_ms,     # Physical hardware execution
                                'results': f'"{str(res)}"',
                                'metadata': f'"{str(p_data)}"',
                                'error_data': f'"{str(calib)}"'
                            }

                            # Atomic persistence
                            pd.DataFrame([row]).to_csv(filepath, mode='a', header=False, index=False)
                            time.sleep((q / 2 + shot / 100) / 2)

                        except Exception as e:
                            print(f"FAILED {p_cfg.instance.name} [Rep {rep}]: {e}")
                            break

        print(f"Batch complete. Data: {filepath}")

    def setUpSampler(self, backend) -> Any:
        """Helper to initialize Sampler based on backend type."""
        from qiskit.providers.backend import BackendV2

        if isinstance(backend, BackendV2):
            from qiskit_ibm_runtime import SamplerV2
            return SamplerV2(mode=backend)
        elif type(backend).__name__ == "QuantinuumConfig":
            from qiskit_ibm_runtime import SamplerV2, fake_provider

            # TODO: Modify hardcoded fake backend for IBM here
            mock = fake_provider.FakeAlgiers()
            return SamplerV2(mode=mock)
        else:
            raise TypeError(f"Expected BackendV2, got {type(backend).__name__}")
        
    def setUpIQM(self, backendName) -> Tuple["BackendV2", Any, str, str]:
        """Sets up IQM backend."""
        from iqm.iqm_client import IQMClient
        from iqm.qiskit_iqm import IQMProvider        
        from qiskit_ibm_runtime import SamplerV2 as Sampler

        try:
            provider = IQMProvider("https://resonance.iqm.tech/", quantum_computer=backendName)
            backend = provider.get_backend()
            sampler = Sampler(mode=backend)
            return backend, sampler, backendName, "IQM"
        except Exception as e:
            raise RuntimeError(f"IQM Setup Error: {e}")

    def setUpIQMOnPrem(self, backendName):
        """
        Sets up ORNL on-prem IQM system.
        """
        from iqm.qiskit_iqm import IQMProvider
        from qiskit_ibm_runtime import SamplerV2 as Sampler

        try:
            token = os.environ["IQM_ONPREM_TOKEN"]

            # The IQM client refuses to mix explicit token= auth with IQM_TOKEN
            # from the environment, so temporarily remove the Resonance token.
            old_iqm_token = os.environ.pop("IQM_TOKEN", None)

            try:
                provider = IQMProvider(
                    "https://qccsw.ccs.ornl.gov/default",
                    token=token
                )

                backend = provider.get_backend()
                sampler = Sampler(mode=backend)

                return backend, sampler, backendName, "IQM_ONPREM"

            finally:
                if old_iqm_token is not None:
                    os.environ["IQM_TOKEN"] = old_iqm_token

        except Exception as e:
            raise RuntimeError(f"IQM On-Prem Setup Error: {e}")

    def setUpIBM(self, backendName) -> Tuple["BackendV2", Any, str, str]:
        """Sets up IBM (handles local Aer and Cloud backends)."""
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

        if "aer" in backendName.lower() or "simulator" in backendName.lower():
            from qiskit_aer import AerSimulator
            backend = AerSimulator()
            return backend, Sampler(), backendName, "IBM"

        try:
            service = QiskitRuntimeService(
                channel="ibm_cloud", 
                token=os.environ["IBM_TOKEN"], 
                instance=os.environ['IBM_INSTANCE']
            )
            backend = service.backend(backendName)
            return backend, Sampler(mode=backend), backendName, "IBM"
        except Exception as e:
            raise RuntimeError(f"IBM Setup Error: {e}")

    def setUpQuantinuum(self, backendName) -> Tuple[Any, Any, str, str]:
        """Sets up Quantinuum via Nexus."""
        import qnexus as qnx
        try:
            backend = qnx.QuantinuumConfig(device_name=backendName)
            sampler = self.setUpSampler(backend)
            return backend, sampler, backendName, "Quantinuum"
        except Exception as e:
            raise ValueError(f"Quantinuum Setup Error: {e}")

    def setUpIonQ(self, backendName) -> Tuple["BackendV2", Any, str, str]:
        """Sets up IonQ (Handles qpu. prefix for hardware, otherwise noisy/ideal sim)."""
        import qiskit_ionq
        from qiskit_ibm_runtime import SamplerV2

        try:
            provider = qiskit_ionq.IonQProvider(os.environ["IONQ_TOKEN"])
            
            if backendName.lower().startswith("qpu."):
                backend = provider.get_backend(backendName)
                print(f"--- REAL HARDWARE: Running on {backendName} ---")
                
            elif backendName.lower() in ["aria-1", "forte-1"]:
                backend = provider.get_backend("ionq_simulator")
                backend.set_options(noise_model=backendName.lower(), optimization_level=1)
                print(f"--- NOISY SIMULATION: Modeling {backendName.lower()} ---")
                
            elif backendName.lower() ==  "forte-enterprise-1":
                backend = provider.get_backend("ionq_simulator")
                backend.set_options(noise_model="forte-1")
                print(f"--- NOISY SIMULATION: Modeling {backendName} ---")

            # 3. Default to ideal simulator
            else:
                backend = provider.get_backend("ionq_simulator")
                print("--- IDEAL SIMULATION: Running on ionq_simulator ---")
                
            return backend, SamplerV2(mode=backend), backendName, "IonQ"
        except Exception as e:
            raise RuntimeError(f"IonQ Setup Error: {e}")

    def setUpCUDAQ(
        self,
        backendName: str = "qpp-cpu",
        gpu_mode: Optional[str] = None,
        precision: Optional[str] = None,
        max_qubits: Optional[int] = None,
        cudaq_options: Optional[dict] = None,
    ) -> Tuple[CudaqBackendConfig, None, str, str]:
        """Sets up CUDA-Q for CPU, single-GPU, or multi-GPU simulated qubit execution."""
        try:
            import cudaq
        except ImportError as e:
            raise RuntimeError(
                "CUDA-Q is not installed in the active environment. "
                "Activate the qmap_cudaq environment or install cudaq."
            ) from e

        raw_name = (backendName or "qpp-cpu").strip()
        lower_name = raw_name.lower()
        normalized_gpu_mode = gpu_mode.lower().strip() if gpu_mode else None
        normalized_precision = precision.lower().strip() if precision else None

        if normalized_gpu_mode in ("multi", "multi-gpu"):
            normalized_gpu_mode = "mgpu"
        elif normalized_gpu_mode == "single-gpu":
            normalized_gpu_mode = "single"

        if normalized_gpu_mode not in (None, "single", "mgpu", "mqpu"):
            raise ValueError(
                f"Unsupported gpu_mode '{gpu_mode}'. Expected one of: single, mgpu, mqpu."
            )
        if normalized_precision not in (None, "fp32", "fp64"):
            raise ValueError(
                f"Unsupported precision '{precision}'. Expected one of: fp32, fp64."
            )

        if lower_name in ("cpu", "qpp-cpu"):
            resolved_target = "qpp-cpu"
            default_max_q = 30
        elif lower_name in ("gpu", "single-gpu", "nvidia"):
            resolved_target = "nvidia"
            if normalized_gpu_mode is None:
                normalized_gpu_mode = "single"
            default_max_q = 38 if normalized_gpu_mode == "mgpu" else 32
        elif lower_name in ("multi-gpu", "mgpu", "nvidia-mgpu"):
            if normalized_gpu_mode is None:
                normalized_gpu_mode = "mgpu"
            if lower_name == "nvidia-mgpu" and cudaq.has_target("nvidia-mgpu"):
                resolved_target = "nvidia-mgpu"
            else:
                resolved_target = "nvidia"
            default_max_q = 38
        elif lower_name in ("mqpu", "nvidia-mqpu"):
            if normalized_gpu_mode is None:
                normalized_gpu_mode = "mqpu"
            if lower_name == "nvidia-mqpu" and cudaq.has_target("nvidia-mqpu"):
                resolved_target = "nvidia-mqpu"
            else:
                resolved_target = "nvidia"
            default_max_q = 32
        elif lower_name in ("tensornet", "tensornet-mps"):
            resolved_target = lower_name
            default_max_q = 50
        elif lower_name == "density-matrix-cpu":
            resolved_target = lower_name
            default_max_q = 16
        else:
            resolved_target = raw_name
            default_max_q = 30

        if not cudaq.has_target(resolved_target):
            available = sorted(t.name for t in cudaq.get_targets())
            raise RuntimeError(
                f"CUDA-Q target '{resolved_target}' (requested via '{backendName}') is not "
                f"available in this environment/hardware. Available targets: {available}"
            )

        option_parts = []
        if resolved_target == "nvidia" and normalized_gpu_mode in ("mgpu", "mqpu"):
            option_parts.append(normalized_gpu_mode)
        if normalized_precision in ("fp32", "fp64"):
            option_parts.append(normalized_precision)

        option_str = ",".join(option_parts) if option_parts else None
        extra = dict(cudaq_options or {})
        target_kwargs = dict(extra)
        if option_str and "option" not in target_kwargs:
            target_kwargs["option"] = option_str

        cudaq.set_target(resolved_target, **target_kwargs)

        target_obj = cudaq.get_target()
        num_gpus = cudaq.num_available_gpus() if hasattr(cudaq, "num_available_gpus") else 0
        num_qpus = target_obj.num_qpus() if hasattr(target_obj, "num_qpus") else 1
        resolved_max_q = int(max_qubits) if max_qubits is not None else default_max_q

        backend_cfg = CudaqBackendConfig(
            target=resolved_target,
            option=target_kwargs.get("option"),
            gpu_mode=normalized_gpu_mode,
            precision=normalized_precision,
            num_gpus=num_gpus,
            num_qpus=num_qpus,
            max_qubits=resolved_max_q,
            extra_options=extra,
        )

        display_name = raw_name
        if backend_cfg.option and backend_cfg.option not in raw_name:
            display_name = f"{raw_name}_{backend_cfg.option.replace(',', '_')}"

        return backend_cfg, None, display_name, "CUDAQ"
