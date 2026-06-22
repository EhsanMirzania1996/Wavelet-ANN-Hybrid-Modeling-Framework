from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentConfig:
    data_path: Path
    sheet_name: str = "Data"
    target_column: str = "Evaporation_mm"
    test_size: float = 0.2
    validation_size: float = 0.15
    lag_steps: int = 4
    wavelet_window: int = 8
    hidden_layers: tuple[int, ...] = (64, 32)
    learning_rate: float = 0.003
    epochs: int = 1200
    batch_size: int = 32
    patience: int = 120
    l2_alpha: float = 1e-4
    gradient_clip: float = 5.0
    random_seed: int = 42
    output_dir: Path = Path("outputs")
    excluded_columns: tuple[str, ...] = ("Month_Name",)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data_path"] = str(self.data_path)
        payload["output_dir"] = str(self.output_dir)
        return payload

