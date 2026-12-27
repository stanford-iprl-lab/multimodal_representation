from unittest.mock import Mock, patch

import numpy as np
import pytest

import trainers.selfsupervised as training
from utils import augment_val


def test_shared_companion_is_added_once():
    names = ["trial_{}_1000.h5".format(i) for i in range(20)]
    validation, train = augment_val(names[:2], names[2:])
    assert sorted(validation) == sorted([names[0], names[1], names[19]])
    assert train == names[2:19]


@pytest.mark.parametrize("seed", [2, 66])
def test_split_keeps_each_file_exactly_once(seed):
    names = ["trial_{}_1000.h5".format(i) for i in range(20)]
    trainer = training.selfsupervised.__new__(training.selfsupervised)
    trainer.configs = dict(dataset="", val_ratio=0.2, ep_length=3, action_dim=4,
                           training_type="selfsupervised", batch_size=4, num_workers=0)
    trainer.device = "cpu"
    trainer.logger = Mock()

    with patch.object(training.os, "listdir", return_value=names), patch.object(
        training, "MultimodalManipulationDataset", side_effect=lambda files, **kw: files
    ), patch.object(training.np, "random", np.random.RandomState(seed)):
        trainer._init_dataloaders()

    assert len(trainer.datasets["val"]) >= 4
    assert sorted(trainer.datasets["train"] + trainer.datasets["val"]) == sorted(names)
