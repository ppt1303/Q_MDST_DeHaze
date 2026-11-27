import sys
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import configs_trainQH2C_6Q_Full_QMDST as c
from models import DSNet
from models.QDSNet import QDSNetEncoder


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(state, dict):
        raise TypeError(f"Invalid checkpoint: {path}")

    return state


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    classical_path = (
        ROOT / "results/checkpoints/QMDST_Research_v1/"
        "H2C_Classical/Sen_Best_PSNR.pth"
    )

    ten_path = (
        ROOT / "results/checkpoints/QMDST_Research_v1/Ten.pth"
    )

    tde_path = (
        ROOT / "results/checkpoints/QMDST_Research_v1/Tde.pth"
    )

    paths = [classical_path, ten_path, tde_path]
    hashes_before = {str(p): sha256(p) for p in paths}

    print("=" * 65)
    print("Q-MDST - 6Q HYBRID INTEGRATION TEST")
    print("=" * 65)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("PyTorch:", torch.__version__)

    # --------------------------------------------------
    # 1. INITIALIZE SIX-QUBIT MODEL
    # --------------------------------------------------

    print("\n[1] INITIALIZING 6Q QDSNET")

    encoder = QDSNetEncoder(
        base_dim=64,
        n_qubits=6,
        n_layers=2,
    ).to(device)

    quantum = encoder.quantum_modulation.quantum
    q_weights = quantum.weights

    print("Qubits:", quantum.n_qubits)
    print("Variational layers:", quantum.n_layers)
    print("Quantum weight shape:", tuple(q_weights.shape))
    print("Quantum parameters:", q_weights.numel())
    print("Quantum device:", q_weights.device)

    assert quantum.n_qubits == 6
    assert quantum.n_layers == 2
    assert tuple(q_weights.shape) == (2, 6, 3)
    assert q_weights.numel() == 36
    assert q_weights.requires_grad
    assert q_weights.device.type == "cpu"

    # --------------------------------------------------
    # 2. LOAD CLASSICAL CHECKPOINT
    # --------------------------------------------------

    print("\n[2] LOADING CLASSICAL CHECKPOINT")

    classical_state = load_checkpoint(classical_path)

    assert len(classical_state) == 124, (
        f"Expected 124 tensors, got {len(classical_state)}"
    )

    result = encoder.load_state_dict(
        classical_state,
        strict=False,
    )

    expected_missing = {
        "quantum_modulation.residual_scale",
        "quantum_modulation.pre_quantum.weight",
        "quantum_modulation.pre_quantum.bias",
        "quantum_modulation.quantum.weights",
        "quantum_modulation.post_quantum.weight",
        "quantum_modulation.post_quantum.bias",
    }

    assert set(result.missing_keys) == expected_missing, (
        f"Unexpected missing keys: {result.missing_keys}"
    )

    assert not result.unexpected_keys, (
        f"Unexpected keys: {result.unexpected_keys}"
    )

    current_state = encoder.state_dict()

    for key, value in classical_state.items():
        assert torch.equal(
            current_state[key].detach().cpu(),
            value.detach().cpu(),
        ), f"Classical tensor mismatch: {key}"

    print("Classical tensors:", len(classical_state))
    print("Classical weights: EXACT MATCH")
    print("New quantum keys:", len(result.missing_keys))
    print("Checkpoint loading: PASSED")

    # --------------------------------------------------
    # 3. DEVICE VERIFICATION
    # --------------------------------------------------

    print("\n[3] DEVICE VERIFICATION")

    print("Classical encoder:", next(encoder.parameters()).device)
    print("Quantum circuit:", q_weights.device)
    print(
        "Pre-quantum:",
        encoder.quantum_modulation.pre_quantum.weight.device,
    )
    print(
        "Post-quantum:",
        encoder.quantum_modulation.post_quantum.weight.device,
    )

    expected_index = (
        torch.cuda.current_device()
        if device.type == "cuda"
        else None
    )

    for name, parameter in [
        (
            "Pre-quantum",
            encoder.quantum_modulation.pre_quantum.weight,
        ),
        (
            "Post-quantum",
            encoder.quantum_modulation.post_quantum.weight,
        ),
    ]:
        actual = parameter.device

        assert actual.type == device.type, (
            f"{name} device mismatch: {actual} vs {device}"
        )

        if device.type == "cuda":
            assert actual.index == expected_index, (
                f"{name} CUDA index mismatch"
            )

        print(f"{name}: DEVICE VERIFIED")


    # --------------------------------------------------
    # 4. LOAD AND FREEZE TEACHERS
    # --------------------------------------------------

    print("\n[4] LOADING TEACHER NETWORKS")

    teacher_encoder = DSNet.Encoder().to(device)
    teacher_decoder = DSNet.Decoder().to(device)

    teacher_encoder.load_state_dict(
        load_checkpoint(ten_path),
        strict=True,
    )

    teacher_decoder.load_state_dict(
        load_checkpoint(tde_path),
        strict=True,
    )

    teacher_encoder.eval()
    teacher_decoder.eval()

    for p in teacher_encoder.parameters():
        p.requires_grad_(False)

    for p in teacher_decoder.parameters():
        p.requires_grad_(False)

    assert all(
        not p.requires_grad
        for p in teacher_encoder.parameters()
    )

    assert all(
        not p.requires_grad
        for p in teacher_decoder.parameters()
    )

    print("Teacher Encoder: STRICT LOAD PASSED | FROZEN")
    print("Teacher Decoder: STRICT LOAD PASSED | FROZEN")

    # --------------------------------------------------
    # 5. HYBRID FORWARD
    # --------------------------------------------------

    print("\n[5] HYBRID FORWARD")

    x = torch.randn(
        1, 3, 256, 256,
        device=device,
    )

    encoder.train()

    with torch.no_grad():
        teacher_features = teacher_encoder(x)
        teacher_output = teacher_decoder(*teacher_features)

    student_features = encoder(x)

    latent, skip1, skip2 = student_features

    print("Input:", tuple(x.shape))
    print("Latent:", tuple(latent.shape))
    print("Skip 1:", tuple(skip1.shape))
    print("Skip 2:", tuple(skip2.shape))

    student_output = teacher_decoder(*student_features)

    print("Teacher output:", tuple(teacher_output.shape))
    print("Student output:", tuple(student_output.shape))

    assert student_output.shape == (1, 3, 256, 256)
    assert teacher_output.shape == (1, 3, 256, 256)

    print("Hybrid forward: PASSED")

    # --------------------------------------------------
    # 6. QUANTUM BACKWARD
    # --------------------------------------------------

    print("\n[6] QUANTUM BACKWARD")

    optimizer = torch.optim.Adam(
        encoder.parameters(),
        lr=c.lr,
        betas=(0.5, 0.999),
    )

    optimizer_ids = {
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    }

    assert id(q_weights) in optimizer_ids

    optimizer.zero_grad(set_to_none=True)

    loss = F.mse_loss(
        student_output,
        torch.zeros_like(student_output),
    )

    loss.backward()

    assert q_weights.grad is not None

    q_grad = q_weights.grad

    assert torch.isfinite(q_grad).all()

    q_grad_norm = torch.linalg.vector_norm(q_grad).item()

    print("Loss:", loss.item())
    print("Quantum gradient:", q_grad_norm)

    assert q_grad_norm > 0, "Quantum gradient is zero!"

    assert all(
        p.grad is None
        for p in teacher_encoder.parameters()
    )

    assert all(
        p.grad is None
        for p in teacher_decoder.parameters()
    )

    # --------------------------------------------------
    # 7. OPTIMIZER UPDATE
    # --------------------------------------------------

    print("\n[7] QUANTUM OPTIMIZER")

    before = q_weights.detach().clone()

    optimizer.step()

    delta = (
        q_weights.detach() - before
    ).abs().max().item()

    print("Quantum weight delta:", delta)

    assert delta > 0, "Quantum weights did not update!"

    print("Quantum optimizer: PASSED")

    # --------------------------------------------------
    # 8. CHECKPOINT PRESERVATION
    # --------------------------------------------------

    print("\n[8] CHECKPOINT PRESERVATION")

    hashes_after = {str(p): sha256(p) for p in paths}

    assert hashes_before == hashes_after

    print("Classical checkpoint: PRESERVED")
    print("Teacher Encoder: PRESERVED")
    print("Teacher Decoder: PRESERVED")

    print("\n" + "=" * 65)
    print("6Q INTEGRATION TEST: PASSED")
    print("6 qubits: PASSED")
    print("36 quantum parameters: PASSED")
    print("124 classical tensors: PRESERVED")
    print("Teacher networks: FROZEN")
    print("Quantum forward/backward: PASSED")
    print("Quantum optimizer update: PASSED")
    print("Original checkpoints: PRESERVED")
    print("No training performed.")
    print("No checkpoint saved or overwritten.")
    print("=" * 65)


if __name__ == "__main__":
    main()

