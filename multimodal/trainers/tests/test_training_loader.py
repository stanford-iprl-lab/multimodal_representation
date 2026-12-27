from unittest.mock import Mock

import pytest
import torch

from trainers.selfsupervised import selfsupervised


@pytest.mark.parametrize("validation", [True, False])
def test_optimizer_only_sees_training_batches(tmp_path, validation):
    trainer = selfsupervised.__new__(selfsupervised)
    trainer.configs = {"max_epoch": 1, "img_record_n": 1, "val_ratio": 0.2 if validation else 0}
    trainer.model = torch.nn.Linear(1, 1)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
    trainer.logger = Mock(log_folder=str(tmp_path))
    (tmp_path / "models").mkdir()
    trainer.global_cnt = {"train": 0, "val": 0}
    trainer.dataloaders = {"train": [1, 2], "val": [3] if validation else []}
    trainer.val_len_data = len(trainer.dataloaders["val"])
    trainer._record_image = Mock()
    seen = []

    def loss_calc(sample):
        seen.append((trainer.model.training, sample))
        loss = trainer.model(torch.tensor([[float(sample)]])).sum()
        return loss, None, (loss.detach(),) * 7, None

    trainer.loss_calc = loss_calc
    trainer.train()

    assert seen == [(True, 1), (True, 2)] + ([(False, 3)] if validation else [])
    assert trainer.global_cnt["train"] == 2
