"""Verify the locked numerical assets distributed with RESOLVAge."""
import hashlib
from pathlib import Path

MODEL_SHA256 = "de73c0b4aed8e77a6f102fff1080dab54ca6890d1818b2e365ee4aab64aca89f"
CONFORMAL_SHA256 = "cc4d83a6a1960200f64c3ae108dcd501892c6e82645d106259222910be0c8795"

EXPECTED_SHA256 = {
    "RESOLVAge_Model.json": MODEL_SHA256,
    "RESOLVAge_Conformal.json": CONFORMAL_SHA256,
}


def verify_locked_models(root=None, model_path=None, calibration_path=None):
    if root is not None:
        root_dir = Path(root)
        for name, digest in EXPECTED_SHA256.items():
            candidate = root_dir / name
            if candidate.exists() or (model_path is None and calibration_path is None):
                if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Model integrity mismatch: {name}")
    for path, name, digest in (
        (model_path, "RESOLVAge_Model.json", MODEL_SHA256),
        (calibration_path, "RESOLVAge_Conformal.json", CONFORMAL_SHA256),
    ):
        if path is not None:
            p = Path(path)
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Model integrity mismatch: {name}")
    return dict(EXPECTED_SHA256)
