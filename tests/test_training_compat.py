from pathlib import Path

import pandas as pd
import torch


def test_secstr_forward_patch_ignores_attention_mask():
    from lib.training_compat import patch_secstr_forward

    class InnerModel:
        def __call__(self, input_ids, attention_mask=None):
            assert attention_mask is None
            return input_ids

    class Predictor:
        def __init__(self):
            self.model = InnerModel()

        def forward(self, input_ids, attention_mask=None):
            return self.model(input_ids, attention_mask)

    patch_secstr_forward(Predictor)
    input_ids = torch.tensor([[1, 2, 3]])

    output = Predictor().forward(input_ids, torch.ones_like(input_ids))

    assert torch.equal(output, input_ids)


def test_compatible_csv_logger_writes_text_and_images(tmp_path):
    from matplotlib import pyplot as plt

    from lib.training_compat import CompatibleCSVLogger

    logger = CompatibleCSVLogger(save_dir=tmp_path, name="training")
    dataframe = pd.DataFrame({"value": [1, 2]})
    figure, axis = plt.subplots()
    axis.plot([0, 1], [1, 0])

    logger.log_text("Outputs", dataframe)
    logger.log_image("Confusion Matrix", [figure])
    plt.close(figure)

    assert (Path(logger.log_dir) / "text" / "Outputs.csv").is_file()
    assert (Path(logger.log_dir) / "images" / "Confusion Matrix_0.png").is_file()


def test_metric_value_normalizes_lightning_metric_names():
    from lib.training_compat import metric_value

    metrics = {
        "Training Loss": torch.tensor(1.25),
        "Validation Loss": 2.5,
        "Validation F1": 0.75,
    }

    assert metric_value(metrics, "train_loss") == 1.25
    assert metric_value(metrics, "val_loss") == 2.5
    assert metric_value(metrics, "Validation F1") == 0.75
    assert metric_value(metrics, "missing_metric", default=9.0) == 9.0
