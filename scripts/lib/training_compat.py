"""Small compatibility helpers for upstream training code."""

from __future__ import annotations

import re
from pathlib import Path

from pytorch_lightning.loggers import CSVLogger


def _normalized_metric_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def metric_value(metrics, *names: str, default: float = 0.0) -> float:
    """Read a Lightning metric by common snake_case or display-name aliases."""
    aliases = {
        "train_loss": {"train_loss", "training_loss"},
        "val_loss": {"val_loss", "validation_loss"},
        "val_accuracy": {
            "val_accuracy",
            "validation_accuracy",
            "val_f1",
            "validation_f1",
        },
        "val_f1": {"val_f1", "validation_f1"},
    }
    normalized = {
        _normalized_metric_name(key): value for key, value in metrics.items()
    }
    for name in names:
        candidates = aliases.get(
            _normalized_metric_name(name), {_normalized_metric_name(name)}
        )
        for candidate in candidates:
            if candidate in normalized:
                return float(normalized[candidate])
    return float(default)


def patch_secstr_forward(predictor_class):
    """Make the official predictor ignore the unsupported attention mask."""
    current = predictor_class.forward
    if getattr(current, "_nucleicbert_forward_patch", False):
        return predictor_class

    def forward(self, input_ids, attention_mask=None):
        return self.model(input_ids)

    forward._nucleicbert_forward_patch = True
    predictor_class.forward = forward
    return predictor_class


class CompatibleCSVLogger(CSVLogger):
    """CSV logger with the WandB-style methods used by upstream modules."""

    def _output_path(self, category: str, filename: str) -> Path:
        path = Path(self.log_dir) / category / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def log_text(self, key, dataframe, **kwargs):
        path = self._output_path("text", f"{key}.csv")
        dataframe.to_csv(path, index=False)

    def log_image(self, key, images, **kwargs):
        import matplotlib.pyplot as plt

        for index, image in enumerate(images):
            path = self._output_path("images", f"{key}_{index}.png")
            if hasattr(image, "savefig"):
                image.savefig(path)
            else:
                plt.imsave(path, image)
