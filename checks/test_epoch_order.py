import pytest
import torch
from torch.utils.data import DataLoader
from fizgig.training.epoch_order import generator_for_epoch, check_prefix
from fizgig.training.prefetch import Prefetch

@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("epoch", [0, 3])
def test_sampler_order_independent_of_checkpoint_time_rng(background, epoch):
    g = torch.Generator()
    data = list(range(19))
    def batches():
        generator_for_epoch(g, 42, epoch)
        return Prefetch(DataLoader(data, batch_size=1, shuffle=True, generator=g), enabled=background)
    expected = [int(x.item()) for x in batches()]
    torch.rand(513)
    actual = [int(x.item()) for x in batches()]
    saved = [[[str(x)], 0.1] for x in expected[:7]]
    assert all(check_prefix((str(x),), i, saved) for i,x in enumerate(actual[:7]))
    assert expected[7:] == actual[7:]
    with pytest.raises(RuntimeError, match="prefix differs"):
        check_prefix(("unexpected",), 0, saved)
