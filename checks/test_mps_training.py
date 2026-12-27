"""Check training state restoration on any host and FP64 recovery on real MPS."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from fizgig.training.numerical_safety import checked_clip_grad_norm
from fizgig.training.state_safety import capture_global_rng, restore_global_rng
from fizgig.training.val_loss import FixedValidation


def test_mps_rng_checkpoint_roundtrip(tmp_path):
    state = torch.tensor([11, 22, 33], dtype=torch.uint8)
    with patch.object(torch.backends.mps, "is_available", return_value=True), \
            patch.object(torch.mps, "get_rng_state", return_value=state), \
            patch.object(torch.mps, "set_rng_state") as restore:
        path = tmp_path / "rng.pt"
        torch.save(capture_global_rng(), path)
        saved = torch.load(path, weights_only=True)
        restore_global_rng(saved)
        restore.assert_called_once()
        assert torch.equal(restore.call_args.args[0], state)
        # A CUDA or older state has no MPS generator. An MPS state can also resume elsewhere.
        restore_global_rng({"torch": saved["torch"]})
        with patch.object(torch.backends.mps, "is_available", return_value=False):
            restore_global_rng(saved)
        restore.assert_called_once()


def test_failed_validation_restores_mps_rng():
    def fail(*args):
        torch.rand(1)
        raise ValueError("injected validation failure")

    validation = FixedValidation(["sample"])
    validation.offer({"item_keys": ["sample"], "latents": torch.zeros(1, 4, 8, 8)})
    cpu_state = torch.get_rng_state()
    state = torch.tensor([1], dtype=torch.uint8)
    with patch.object(torch.backends.mps, "is_available", return_value=True), \
            patch.object(torch.mps, "get_rng_state", return_value=state), \
            patch.object(torch.mps, "set_rng_state") as restore:
        with pytest.raises(ValueError, match="injected"):
            validation.run(SimpleNamespace(batch_cond=fail), None, "cpu")
        restore.assert_called_once_with(state)
        assert torch.equal(cpu_state, torch.get_rng_state())


def test_sdxl_text_unload_releases_the_mps_cache():
    from fizgig.sdxl.driver import _TextEncoders
    encoders = _TextEncoders.__new__(_TextEncoders)
    encoders.device = torch.device("mps")
    encoders.te1, encoders.te2 = torch.nn.Identity(), torch.nn.Identity()
    with patch.object(torch.mps, "empty_cache") as release:
        encoders.unload()
        release.assert_called_once_with()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_mps_large_finite_gradient_norm_recovery():
    param = torch.nn.Parameter(torch.zeros(2, device="mps"))
    param.grad = torch.tensor([1e20, -1e20], device="mps")
    norm = checked_clip_grad_norm([param], 1., "MPS")
    assert torch.isfinite(norm)
    torch.testing.assert_close(param.grad.cpu().norm(), torch.tensor(1.))
