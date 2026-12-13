"""CPU-sized integration checks for Krea 2's Global replay path."""

import pytest
import torch

from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT


def _tiny_dit(layers=2, patch=1):
    config = SingleMMDiTConfig(
        features=16,
        tdim=16,
        txtdim=16,
        heads=1,
        multiplier=2,
        layers=layers,
        patch=patch,
        channels=2,
        bias=True,
        txtlayers=1,
        txtheads=1,
        txtkvheads=1,
    )
    dit = SingleStreamDiT(config, attn_mode="torch", split_attn=False)
    dit.eval().requires_grad_(False)
    # Simulate the trainable adapter weights that are attached inside the main blocks in a real run.
    for block in dit.blocks:
        block.mlp.gate.weight.requires_grad_(True)
    return dit


def test_block_local_global_replay_matches_full_model_loss_and_gradients():
    import copy

    torch.manual_seed(7)
    dit_replay = _tiny_dit()
    dit_direct = copy.deepcopy(dit_replay)
    replay_driver = Krea2Driver()
    replay_driver.set_options({"training_method": "global_replay"})

    direct_driver = Krea2Driver()
    latents = torch.randn(1, 2, 4, 4)
    cond = {
        "hidden_states": torch.randn(1, 3, 1, 16),
        "attention_mask": torch.tensor([[True, True, True]]),
    }
    loss_replay, info = replay_driver.training_loss(
        dit_replay, latents, cond, torch.Generator().manual_seed(1234))
    loss_direct, _ = direct_driver.training_loss(
        dit_direct, latents, cond, torch.Generator().manual_seed(1234))

    assert info["block_local"] is True
    assert info["block_local_phase"] == "global_replay"
    assert len(dit_replay.blocks) == 2
    assert loss_replay.ndim == 0 and torch.isfinite(loss_replay)
    assert torch.allclose(loss_replay, loss_direct.detach(), rtol=2e-3, atol=2e-3)

    replay_driver.backward_training_loss(0.5)
    (loss_direct * 0.5).backward()

    for replay_block, direct_block in zip(dit_replay.blocks, dit_direct.blocks):
        replay_grad = replay_block.mlp.gate.weight.grad
        direct_grad = direct_block.mlp.gate.weight.grad
        assert replay_grad is not None and direct_grad is not None
        assert torch.allclose(replay_grad, direct_grad, rtol=2e-2, atol=2e-3)
    assert all(parameter.grad is None for parameter in dit_replay.first.parameters())
    assert all(parameter.grad is None for parameter in dit_replay.tmlp.parameters())
    assert all(parameter.grad is None for parameter in dit_replay.last.parameters())
    # The auxiliary heads live outside the DiT, and therefore outside a normal LoRA export.
    assert not any("block_local" in key for key in dit_replay.state_dict())


def test_block_local_global_replay_matches_full_model_across_28_blocks():
    import copy

    torch.manual_seed(29)
    dit_replay = _tiny_dit(layers=28)
    dit_direct = copy.deepcopy(dit_replay)
    replay_driver = Krea2Driver()
    replay_driver.set_options({"training_method": "global_replay"})
    direct_driver = Krea2Driver()

    latents = torch.randn(1, 2, 4, 4)
    cond = {
        "hidden_states": torch.randn(1, 3, 1, 16),
        "attention_mask": torch.tensor([[True, True, True]]),
    }
    replay_loss, _ = replay_driver.training_loss(
        dit_replay, latents, cond, torch.Generator().manual_seed(7654))
    direct_loss, _ = direct_driver.training_loss(
        dit_direct, latents, cond, torch.Generator().manual_seed(7654))
    assert torch.allclose(replay_loss, direct_loss.detach(), rtol=2e-3, atol=2e-3)

    replay_driver.backward_training_loss(0.25)
    (direct_loss * 0.25).backward()
    for index, (replay_block, direct_block) in enumerate(zip(dit_replay.blocks, dit_direct.blocks)):
        replay_grad = replay_block.mlp.gate.weight.grad
        direct_grad = direct_block.mlp.gate.weight.grad
        assert replay_grad is not None and direct_grad is not None, f"missing gradient at block {index}"
        assert torch.allclose(replay_grad, direct_grad, rtol=2e-2, atol=2e-3), f"gradient mismatch at block {index}"


def test_validation_uses_the_normal_global_forward_path():
    dit = _tiny_dit()
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay"})

    latents = torch.randn(1, 2, 4, 4)
    cond = {
        "hidden_states": torch.randn(1, 3, 1, 16),
        "attention_mask": torch.tensor([[True, True, True]]),
    }
    with torch.no_grad():
        loss, info = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(1234))

    assert "block_local" not in info
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert getattr(driver, "_pending_block_local", None) is None


def _selective_tiny_dit(layers=2):
    from fizgig.families.lora import LoRALinear, TRAINABLE

    dit = _tiny_dit(layers=layers)
    wrapped = {}
    for index, block in enumerate(dit.blocks):
        name = f"blocks.{index}.mlp.gate"
        layer = LoRALinear(block.mlp.gate)
        layer.add(TRAINABLE, rank=2, alpha=2, trainable=True)
        block.mlp.gate = layer
        wrapped[name] = layer
    net = type("FakeLoRANet", (), {"wrapped": wrapped})()
    return dit, net


def test_selective_global_replay_scores_actual_optimizer_direction_and_reactivates():
    dit, net = _selective_tiny_dit(layers=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=2, score_decay=0.5)

    block_params = driver._selective_params_by_block
    # Displacement since the last probe (here: since configure), then the fresh probe gradient g = +1:
    # block 0 moved against g (downhill); block 1 moved along it (uphill).
    with torch.no_grad():
        for parameter in block_params[0]:
            parameter.add_(-0.1)
        for parameter in block_params[1]:
            parameter.add_(0.1)
    for values in block_params.values():
        for parameter in values:
            parameter.grad = torch.ones_like(parameter)

    snapshot = driver.selective_snapshot_before_step()
    assert snapshot is not None and set(snapshot["cosines"]) == {0, 1}
    status = driver.finish_selective_optimizer_step(snapshot)

    assert status["kind"] == "probe"
    assert status["active"] == 1
    assert driver.selective_active_blocks() == [0]
    assert all(p.requires_grad for p in block_params[0])
    assert all(not p.requires_grad for p in block_params[1])
    assert driver._selective_scores[0] > 0
    assert driver._selective_scores[1] < 0

    # After one selective window, all blocks wake for the next full probe update.
    status = driver.finish_selective_optimizer_step(None)
    assert status["kind"] == "reactivation"
    assert driver.selective_active_blocks() == [0, 1]
    assert all(p.requires_grad for values in block_params.values() for p in values)


def test_selective_global_replay_skips_adapter_grads_but_propagates_through_block():
    dit, net = _selective_tiny_dit(layers=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=2)
    driver._selective_active = {0}
    driver._set_selective_active_parameters()

    latents = torch.randn(1, 2, 4, 4)
    cond = {
        "hidden_states": torch.randn(1, 3, 1, 16),
        "attention_mask": torch.tensor([[True, True, True]]),
    }
    loss, info = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(2468))
    assert info["block_local"] is True
    assert info["block_local_phase"] == "global_replay"
    assert torch.isfinite(loss)
    driver.backward_training_loss()

    assert any(p.grad is not None for p in driver._selective_params_by_block[0])
    assert all(p.grad is None for p in driver._selective_params_by_block[1])


def test_krea2_training_method_is_standard_or_global_replay_with_a_block_check_toggle():
    from fizgig.families.registry import get as get_family
    from fizgig.families.launch import option_tokens

    desc = get_family("krea2")
    options = {option.key: option for option in desc.options}
    method, check = options["KREA2_TRAINING_METHOD"], options["KREA2_SELECTIVE_BLOCK_CHECK"]
    assert method.choice_labels() == ["Standard", "Global replay"] and method.default == "Standard"
    assert check.kind == "check" and check.default == ""      # off by default: every block trains every update

    def tokens(values):
        return option_tokens(desc, {"FAMILY_OPTIONS": values})[0]

    # Standard sends nothing (it trains exactly as before), and the check is not sent with it
    assert tokens({}) == []
    assert tokens({"KREA2_TRAINING_METHOD": "Standard", "KREA2_SELECTIVE_BLOCK_CHECK": "1"}) == []
    assert tokens({"KREA2_TRAINING_METHOD": "Global replay", "KREA2_SELECTIVE_BLOCK_CHECK": "1"}) == [
        "--family_option", "training_method=global_replay", "--family_option", "selective_block_check=1"]
    assert tokens({"KREA2_TRAINING_METHOD": "Global replay", "KREA2_SELECTIVE_BLOCK_CHECK": ""}) == [
        "--family_option", "training_method=global_replay"]
    # the tick left at its default sends no check: Global replay with every block training
    assert tokens({"KREA2_TRAINING_METHOD": "Global replay"}) == ["--family_option", "training_method=global_replay"]
    # the test build's SGR label lands on Global replay; its dropped methods land on Standard
    assert method.pick("Selective global replay H2D (experimental)") == "Global replay"
    for gone in ("Standard backprop", "Blockwise flow (experimental)", "Blockwise flow H2D (experimental)",
                 "Block-local flow matching (experimental)", "Residual-path hybrid (experimental)",
                 "Residual-path hybrid H2D (experimental)", "Residual-path hybrid H2D — selective A (experimental)"):
        assert method.pick(gone) == "Standard", gone


def test_driver_method_names_toggle_and_dropped_methods():
    def driver_for(options):
        driver = Krea2Driver()
        driver.set_options(options)
        return driver

    on = driver_for({"training_method": "global_replay", "selective_block_check": "1"})
    off = driver_for({"training_method": "global_replay"})
    assert on.global_replay and on.selective_global_replay and on.manual_loss_backward
    assert off.global_replay and not off.selective_global_replay and off.manual_loss_backward
    for old in ("selective_global_replay", "selective_global_replay_h2d"):    # the test build's names: check on
        assert driver_for({"training_method": old}).selective_global_replay is True
    for gone in ("", "block_local", "block_local_h2d", "residual_path_hybrid", "residual_path_hybrid_h2d_selective_a"):
        driver = driver_for({"training_method": gone})
        assert not driver.global_replay and not driver.selective_global_replay and not driver.manual_loss_backward
    with pytest.raises(RuntimeError):
        dit, net = _selective_tiny_dit(layers=2)
        off.configure_selective_global_replay(dit, net)


def test_block_check_off_trains_every_block_with_no_probes():
    dit, net = _selective_tiny_dit(layers=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay"})
    latents = torch.randn(1, 2, 4, 4)
    cond = {"hidden_states": torch.randn(1, 3, 1, 16), "attention_mask": torch.tensor([[True, True, True]])}
    for step in range(20):
        loss, info = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(step))
        assert info["block_local_phase"] == "global_replay"
        driver.backward_training_loss()
        assert driver.selective_snapshot_before_step() is None
        assert driver.finish_selective_optimizer_step(None) is None
        assert driver.selective_state_dict() is None
        for layer in net.wrapped.values():
            assert all(p.grad is not None and p.requires_grad for p in layer.adapters.parameters())
            for p in layer.adapters.parameters():
                p.grad = None


def test_selective_global_replay_state_round_trips():
    dit, net = _selective_tiny_dit(layers=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=3, score_decay=0.5)
    driver._selective_scores = [0.2, -0.1]
    driver._selective_active = {0}
    driver._selective_optimizer_steps = 8
    driver._set_selective_active_parameters()
    state = driver.selective_state_dict(include_anchors=True)

    restored_dit, restored_net = _selective_tiny_dit(layers=2)
    restored = Krea2Driver()
    restored.set_options({"training_method": "selective_global_replay"})
    restored.configure_selective_global_replay(restored_dit, restored_net, warmup_updates=1, reactivate_every=3,
                                               score_decay=0.5)
    restored.load_selective_state_dict(state)

    actual = restored.selective_state_dict(include_anchors=True)
    expected_anchors = state.pop("anchors")
    actual_anchors = actual.pop("anchors")
    assert actual == state
    for key in expected_anchors:
        assert torch.equal(expected_anchors[key], actual_anchors[key])
    assert all(p.requires_grad for p in restored._selective_params_by_block[0])
    assert all(not p.requires_grad for p in restored._selective_params_by_block[1])


@pytest.mark.parametrize(
    "method,active_blocks",
    [
        ("global_replay", None),
        ("selective_global_replay_h2d", {0, 2, 4, 6}),
    ],
)
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_h2d_replay_matches_global_loss_and_active_lora_gradients(method, active_blocks, batch, execution):
    """H2D-only ring reuse is safe for manual replay: each block's graph is backpropagated before a slot is reused."""
    import copy
    from fizgig.families.lora import LoRALinear, TRAINABLE
    from fizgig.krea2 import offloading
    from fizgig.training.execution_precision import ExecutionPolicy

    def make_lora_dit(seed=9102):
        torch.manual_seed(seed)
        dit = _tiny_dit(layers=8)
        wrapped = {}
        for index, block in enumerate(dit.blocks):
            base = block.mlp.gate
            base.weight.requires_grad_(False)  # base weights stay frozen and are eligible for H2D streaming
            layer = LoRALinear(base)
            layer.add(TRAINABLE, rank=2, alpha=2, trainable=True)
            torch.nn.init.normal_(layer.adapters[TRAINABLE][1].weight, std=0.02)
            block.mlp.gate = layer
            wrapped[f"blocks.{index}.mlp.gate"] = layer
        return dit, type("FakeLoRANet", (), {"wrapped": wrapped})()

    dit_replay, net = make_lora_dit()
    dit_direct = copy.deepcopy(dit_replay)
    replay_driver = Krea2Driver()
    replay_driver.configure_execution(ExecutionPolicy(execution, execution))
    replay_driver.set_options({"training_method": method})
    assert replay_driver.global_replay is True
    assert replay_driver.selective_global_replay is (method == "selective_global_replay_h2d")
    replay_driver.enable_block_swap(dit_replay, 2, "cpu", supports_backward=True, send_only=True)
    assert isinstance(dit_replay.offloader, offloading.LoRAStreamOffloader)
    if method == "selective_global_replay_h2d":
        replay_driver.configure_selective_global_replay(dit_replay, net, warmup_updates=1, reactivate_every=2)
        replay_driver._selective_active = set(active_blocks)
        replay_driver._set_selective_active_parameters()

    direct_driver = Krea2Driver()
    direct_driver.configure_execution(ExecutionPolicy(execution, execution))
    latents = torch.randn(batch, 2, 4, 4)
    cond = {
        "hidden_states": torch.randn(batch, 3, 1, 16),
        "attention_mask": torch.tensor([[True, True, True]] * batch),
    }
    replay_fn = replay_driver.training_loss if batch == 1 else replay_driver.training_loss_batch
    direct_fn = direct_driver.training_loss if batch == 1 else direct_driver.training_loss_batch
    replay_loss, info = replay_fn(dit_replay, latents, cond, torch.Generator().manual_seed(24680))
    direct_loss, _ = direct_fn(dit_direct, latents, cond, torch.Generator().manual_seed(24680))
    assert replay_driver._pending_block_local is not None
    assert torch.allclose(replay_loss, direct_loss.detach(), rtol=2e-3, atol=2e-3)

    replay_driver.backward_training_loss(0.4)
    (direct_loss * 0.4).backward()

    for index, (replay_block, direct_block) in enumerate(zip(dit_replay.blocks, dit_direct.blocks)):
        replay_params = list(replay_block.mlp.gate.adapters[TRAINABLE].parameters())
        direct_params = list(direct_block.mlp.gate.adapters[TRAINABLE].parameters())
        if active_blocks is None or index in active_blocks:
            for actual, expected in zip(replay_params, direct_params):
                assert actual.grad is not None and expected.grad is not None, f"missing gradient at block {index}"
                assert torch.allclose(actual.grad, expected.grad, rtol=2e-2, atol=2e-3), f"gradient mismatch at block {index}"
        else:
            assert all(parameter.grad is None for parameter in replay_params), f"inactive block {index} received a gradient"


def _run_selective_with_real_optimizer(driver, block_params, targets, curvature, lr, updates):
    """Drive the selective scorer with a real SGD optimizer on a per-block quadratic loss. A block whose
    curvature * lr > 1 overshoots its minimum on every step, so its loss climbs: it is genuinely uphill."""
    params = [p for values in block_params.values() for p in values]
    optimizer = torch.optim.SGD(params, lr=lr)
    statuses = []
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        for index, values in block_params.items():
            for parameter, target in zip(values, targets[index]):
                if parameter.requires_grad:
                    loss = loss + 0.5 * curvature[index] * ((parameter - target) ** 2).sum()
        loss.backward()
        snapshot = driver.selective_snapshot_before_step()
        optimizer.step()
        statuses.append(driver.finish_selective_optimizer_step(snapshot))
    return statuses


def test_selective_global_replay_drops_a_block_whose_real_optimizer_steps_go_uphill():
    torch.manual_seed(3)
    dit, net = _selective_tiny_dit(layers=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=4, reactivate_every=4, score_decay=0.5)
    block_params = driver._selective_params_by_block
    targets = {i: [torch.randn_like(p) for p in values] for i, values in block_params.items()}
    # lr 0.1: block 0 (curvature 1) descends smoothly; block 1 (curvature 15, lr*curvature = 1.5) overshoots.
    statuses = _run_selective_with_real_optimizer(driver, block_params, targets, {0: 1.0, 1: 15.0}, 0.1, 4)

    assert statuses[-1]["kind"] == "probe"
    assert driver._selective_scores[0] > 0
    assert driver._selective_scores[1] < 0
    assert driver.selective_active_blocks() == [0]
    assert all(not p.requires_grad for p in block_params[1])


def test_selective_global_replay_keeps_every_block_that_descends():
    torch.manual_seed(4)
    dit, net = _selective_tiny_dit(layers=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=4, reactivate_every=4, score_decay=0.5)
    block_params = driver._selective_params_by_block
    targets = {i: [torch.randn_like(p) for p in values] for i, values in block_params.items()}
    _run_selective_with_real_optimizer(driver, block_params, targets, {0: 1.0, 1: 2.0}, 0.1, 12)
    assert driver.selective_active_blocks() == [0, 1]


def _polora_lora_dit(layers=4, seed=9102):
    from fizgig.families.lora import LoRALinear, TRAINABLE

    torch.manual_seed(seed)
    dit = _tiny_dit(layers=layers)
    wrapped = {}
    for index, block in enumerate(dit.blocks):
        base = block.mlp.gate
        base.weight.requires_grad_(False)
        layer = LoRALinear(base)
        layer.add(TRAINABLE, rank=2, alpha=2, trainable=True)
        torch.nn.init.normal_(layer.adapters[TRAINABLE][1].weight, std=0.02)
        block.mlp.gate = layer
        wrapped[f"blocks.{index}.mlp.gate"] = layer
    return dit, type("FakeLoRANet", (), {"wrapped": wrapped})()


def _replay_inputs():
    return torch.randn(1, 2, 4, 4), {"hidden_states": torch.randn(1, 3, 1, 16),
                                     "attention_mask": torch.tensor([[True, True, True]])}


def test_trainer_no_longer_rejects_polora_with_global_replay():
    import inspect
    from fizgig.families import train

    src = inspect.getsource(train._train_family)
    assert "PoLoRA (its paired optimizer" not in src
    assert 'unsupported.append("Network Type must be standard LoRA (not LoKR)")' in src   # the other refusals stay


def test_polora_with_global_replay_and_the_check_off_steps_every_pair():
    # (that the replay's gradients are Standard's is the job of the checks above; this one runs PoLoRA on them)
    from fizgig.training.optimizers import polora_pairs
    from fizgig.training.polora import Polora

    dit, net = _polora_lora_dit()
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay"})          # the check at its default: off
    assert driver.global_replay and not driver.selective_global_replay
    pairs = polora_pairs(net)
    assert len(pairs) == 4
    opt = Polora(pairs=pairs, lr=2e-2, compile=False)
    torch.manual_seed(11)
    for step in range(4):
        latents, cond = _replay_inputs()
        before = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
        opt.zero_grad(set_to_none=True)
        _, info = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(100 + step))
        assert info["block_local_phase"] == "global_replay"
        driver.backward_training_loss()
        assert driver.selective_snapshot_before_step() is None
        assert all(A.grad is not None and B.grad is not None for A, B in pairs)   # every block, every update
        opt.step()
        assert driver.finish_selective_optimizer_step(None) is None
        for (A, B), (A0, B0) in zip(pairs, before):
            assert not torch.equal(A, A0) and not torch.equal(B, B0)
            assert torch.isfinite(A).all() and torch.isfinite(B).all()
    assert opt._step_count == 4


def test_polora_with_the_selective_block_check_leaves_paused_blocks_alone():
    from fizgig.training.optimizers import polora_pairs
    from fizgig.training.polora import Polora

    dit, net = _polora_lora_dit()
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=2)
    pairs = polora_pairs(net)                                       # built with every block active, as in train.py
    opt = Polora(pairs=pairs, lr=2e-2, compile=False)
    by_block = [pairs[i] for i in range(4)]

    def update(active=None):
        if active is not None:
            driver._selective_active = set(active)
            driver._set_selective_active_parameters()
        opt.zero_grad(set_to_none=True)
        latents, cond = _replay_inputs()
        driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(7))
        driver.backward_training_loss()
        snapshot = driver.selective_snapshot_before_step()
        opt.step()
        return driver.finish_selective_optimizer_step(snapshot)

    torch.manual_seed(5)
    update()                                                         # every block trains first
    weights = [(A.detach().clone(), B.detach().clone()) for A, B in by_block]
    state = {i: {k: v.clone() for k, v in opt.pair_state[i].items()} for i in range(4)}
    update(active={0, 2})                                            # blocks 1 and 3 paused for this update
    for i, (A, B) in enumerate(by_block):
        moved = not torch.equal(A, weights[i][0])
        if i in (1, 3):
            assert not moved and torch.equal(B, weights[i][1]), f"paused block {i} moved"
            assert all(torch.equal(v, state[i][k]) for k, v in opt.pair_state[i].items()), f"block {i} state changed"
        else:
            assert moved, f"active block {i} did not step"
    # the check's own probes and wake-ups run beside PoLoRA without a refused step
    for _ in range(6):
        update()
    assert all(torch.isfinite(A).all() and torch.isfinite(B).all() for A, B in pairs)


@pytest.mark.parametrize("method", ["global_replay", "selective_global_replay_h2d"])
@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_training_maps_capture_with_global_replay(method, execution):
    """Training maps run independent inference forwards; they never use the replay backward graph."""
    from fizgig.training.train_maps import TrainingMaps

    torch.manual_seed(83)
    dit = _tiny_dit(layers=2, patch=2)
    driver = Krea2Driver()
    from fizgig.training.execution_precision import ExecutionPolicy
    driver.configure_execution(ExecutionPolicy(execution, execution))
    driver.set_options({"training_method": method})

    # The map-capture path loads the same cache keys as the dataset and calls driver.predict().
    maps = TrainingMaps.__new__(TrainingMaps)
    maps.ts = (0.5,)
    maps.keys = ["photo"]
    maps.seed = 1234
    maps.trig = {}
    maps.batches = {
        "photo": {
            "latents": torch.randn(1, 2, 4, 4),
            "cond__hidden_states": torch.randn(1, 3, 1, 16),
            "cond__attention_mask": torch.tensor([[True, True, True]]),
        }
    }

    class Adapter:
        multipliers = []

        def set_trainable_multiplier(self, value):
            self.multipliers.append(value)

    adapter = Adapter()
    output = maps._run(driver, dit, adapter, torch.device("cpu"), swapped=False, ema=None, epoch=1)
    image = output["photo"]["0.5"]
    assert set(image) == {"loss", "effect"}
    for kind in ("loss", "effect"):
        grid = image[kind]
        assert grid["w"] == 2 and grid["h"] == 2
        assert len(grid["v"]) == 4
        assert all(float("-inf") < v < float("inf") for v in grid["v"])
    assert adapter.multipliers == [0.0, 1.0]
    assert getattr(driver, "_pending_block_local", None) is None
    assert all(p.grad is None for p in dit.parameters())


def test_global_replay_training_maps_are_not_rejected_by_start():
    """The model's declared Training Maps capability applies to Global Replay too."""
    from fizgig.families.registry import get as get_family
    from fizgig.families import launch

    desc = get_family("krea2")
    assert desc.training_maps
    assert not hasattr(launch, "krea2_method_problems")
    # The shared Start check does not need a special Global Replay exception:
    # map collection is a separate no-grad activity, not part of training backward.


@pytest.mark.parametrize("method", ["global_replay", "selective_global_replay_h2d"])
@pytest.mark.parametrize("mask_kind", ["hard", "soft", "prior", "all_white"])
@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_masked_global_replay_matches_standard_loss_gradients_and_optimizer_step(method, mask_kind, execution):
    """The mask must shape every block's real gradient, not merely the logged scalar loss.

    Tests patch averaging (patch=2), hard/soft weights, all-white compatibility and masked
    prior preservation. AdamW and SGD receive the *same* masked gradients from either method.
    """
    import copy

    torch.manual_seed(119)
    replay_dit = _tiny_dit(layers=2, patch=2)
    standard_dit = copy.deepcopy(replay_dit)
    replay = Krea2Driver()
    replay.set_options({"training_method": method})
    standard = Krea2Driver()
    from fizgig.training.execution_precision import ExecutionPolicy
    for driver in (replay, standard):
        driver.configure_execution(ExecutionPolicy(execution, execution))
    latents = torch.randn(1, 2, 4, 4)
    cond = {
        "hidden_states": torch.randn(1, 3, 1, 16),
        "attention_mask": torch.tensor([[True, True, True]]),
    }
    if mask_kind == "all_white":
        mask = torch.ones(1, 1, 4, 4)
    elif mask_kind == "hard":
        mask = torch.ones(1, 1, 4, 4)
        mask[..., :, :2] = 0.1  # the floor is already applied by the training loop
    else:
        mask = torch.tensor([[[[0.1, 0.4, 0.7, 1.0],
                               [0.2, 0.5, 0.8, 1.0],
                               [0.3, 0.5, 0.6, 0.9],
                               [0.4, 0.6, 0.8, 1.0]]]])

    class ShiftedPrior:
        weight = 0.7

        def base(self, forward):
            # Deliberately different from the current prediction, to test prior gradients too.
            return forward().detach().float() + 0.12

    extra = {"loss_mask": mask}
    if mask_kind == "prior":
        extra["prior"] = ShiftedPrior()

    replay_loss, info = replay.training_loss(
        replay_dit, latents, cond, torch.Generator().manual_seed(5432), **extra)
    direct_loss, _ = standard.training_loss(
        standard_dit, latents, cond, torch.Generator().manual_seed(5432), **extra)
    assert info["block_local"] is True
    assert torch.allclose(replay_loss, direct_loss.detach(), rtol=2e-3, atol=2e-3)

    replay.backward_training_loss(0.4)
    (direct_loss * 0.4).backward()
    replay_params = [block.mlp.gate.weight for block in replay_dit.blocks]
    direct_params = [block.mlp.gate.weight for block in standard_dit.blocks]
    for a, b in zip(replay_params, direct_params):
        assert a.grad is not None and b.grad is not None
        assert torch.allclose(a.grad, b.grad, rtol=2e-2, atol=2e-3)

    optim_cls = torch.optim.AdamW if mask_kind in ("hard", "prior") else torch.optim.SGD
    opts = [optim_cls(params, lr=1e-3) for params in (replay_params, direct_params)]
    for opt in opts:
        opt.step()
    for a, b in zip(replay_params, direct_params):
        assert torch.allclose(a, b, rtol=2e-3, atol=2e-3)

@pytest.mark.parametrize("optimizer_id", ["muon_me", "polaris_me"])
@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_me_optimizer_replay_lifecycle(optimizer_id, selective, batch, execution):
    """Actual Krea2 replay, real factory, bounded updates and disk-format continuation.

    Selective is an engineering test, not yet enabled at the trainer boundary.
    Resume covers the suspended window and the next scheduled probe.
    """
    import copy
    import io
    from fizgig.training.optimizers import create_optimizer, polora_pairs
    from fizgig.training.execution_precision import ExecutionPolicy, LossScaleTransaction

    def build():
        dit, net = _polora_lora_dit()
        driver = Krea2Driver()
        driver.configure_execution(ExecutionPolicy(execution, execution))
        driver._loss_scale_transaction = LossScaleTransaction("cpu", init_scale=32.) if execution == "fp16" else None
        driver.set_options({"training_method": "global_replay",
                            "selective_block_check": "1" if selective else "0"})
        assert driver.global_replay and driver.selective_global_replay == selective
        if selective:
            driver.configure_selective_global_replay(
                dit, net, warmup_updates=1, reactivate_every=3)
        pairs = polora_pairs(net)
        flat = [p for pair in pairs for p in pair]
        args = "chunk_memory_mib=0.001"
        if optimizer_id == "polaris_me":
            opt, label = create_optimizer(optimizer_id, pairs, .02, args + " compile=False")
        else:
            opt, label = create_optimizer(optimizer_id, flat, .00045, args)
        assert label.split("(", 1)[0] == optimizer_id and "fallback" not in label.lower()
        if optimizer_id == "muon_me":
            from fizgig.training.muon_me import MuonME
            assert isinstance(opt, MuonME)
        else:
            from fizgig.training.polora import Polora
            assert isinstance(opt, Polora) and opt.chunk_memory_mib == .001
        return dit, driver, pairs, opt

    def update(dit, driver, pairs, opt, latents, cond, seed):
        active = set(driver.selective_active_blocks()) if selective else set(range(len(pairs)))
        opt.zero_grad(set_to_none=True)
        loss_fn = driver.training_loss if batch == 1 else driver.training_loss_batch
        loss, _ = loss_fn(dit, latents, cond, torch.Generator().manual_seed(seed))
        driver.backward_replay_loss(loss)
        tx = driver._loss_scale_transaction
        if tx is not None:
            assert tx.prepare(opt)
        for i, pair in enumerate(pairs):
            for p in pair:
                assert (p.grad is not None) == (i in active)
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
        snapshot = driver.selective_snapshot_before_step()
        opt.step()
        if tx is not None:
            tx.finish()
        driver.finish_selective_optimizer_step(snapshot)
        return active

    def local_state(opt, pairs, index):
        if optimizer_id == "polaris_me":
            return {k: v.detach().clone() for k, v in opt.pair_state[index].items()}
        return {f"{j}:{k}": v.detach().clone()
                for j, p in enumerate(pairs[index]) for k, v in opt.state[p].items()
                if torch.is_tensor(v)}

    dit, driver, pairs, opt = build()
    torch.manual_seed(51)
    latents, cond = _replay_inputs()
    latents = latents.repeat(batch, 1, 1, 1)
    cond = {k: v.repeat((batch,) + (1,) * (v.ndim - 1)) for k, v in cond.items()}
    before = [[p.detach().clone() for p in pair] for pair in pairs]
    update(dit, driver, pairs, opt, latents, cond, 101)
    for i, pair in enumerate(pairs):
        assert all(torch.isfinite(p).all() and not torch.equal(p, q)
                   for p, q in zip(pair, before[i]))

    if selective:
        # Force an actual suspended window, independent of stochastic probe scores.
        driver._selective_active = {0, 2}
        driver._set_selective_active_parameters()
    old_weights = [[p.detach().clone() for p in pair] for pair in pairs]
    old_state = [local_state(opt, pairs, i) for i in range(len(pairs))]
    active = update(dit, driver, pairs, opt, latents, cond, 102)
    for i, pair in enumerate(pairs):
        now = local_state(opt, pairs, i)
        assert now.keys() == old_state[i].keys()
        if i not in active:
            assert all(torch.equal(p, q) for p, q in zip(pair, old_weights[i]))
            assert all(torch.equal(now[k], old_state[i][k]) for k in now)
        else:
            assert any(not torch.equal(p, q) for p, q in zip(pair, old_weights[i]))

    stream = io.BytesIO()
    torch.save({"model": dit.state_dict(), "optimizer": opt.state_dict(),
                "selective": driver.selective_state_dict(include_anchors=True),
                "scaler": driver._loss_scale_transaction.state_dict() if execution == "fp16" else None}, stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)
    other, restored_driver, restored_pairs, restored_opt = build()
    other.load_state_dict(saved["model"])
    restored_opt.load_state_dict(saved["optimizer"])
    if execution == "fp16":
        restored_driver._loss_scale_transaction.load_state_dict(saved["scaler"])
    if selective:
        restored_driver.load_selective_state_dict(saved["selective"])
        assert restored_driver.selective_active_blocks() == driver.selective_active_blocks()
    # Step 3 is the non-probe update just before scheduled reactivation.
    a = update(dit, driver, pairs, opt, latents, cond, 103)
    b = update(other, restored_driver, restored_pairs, restored_opt, latents, cond, 103)
    assert a == b
    for i, (pair, restored) in enumerate(zip(pairs, restored_pairs)):
        for p, q in zip(pair, restored):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        now, then = local_state(opt, pairs, i), local_state(restored_opt, restored_pairs, i)
        assert now.keys() == then.keys()
        for key in now:
            torch.testing.assert_close(now[key], then[key], rtol=0, atol=0)
    if selective:
        assert driver.selective_active_blocks() == restored_driver.selective_active_blocks() == list(range(len(pairs)))
        before = [[p.detach().clone() for p in pair] for pair in restored_pairs]
        update(dit, driver, pairs, opt, latents, cond, 104)
        update(other, restored_driver, restored_pairs, restored_opt, latents, cond, 104)
        assert driver.selective_state_dict() == restored_driver.selective_state_dict()
        for i, pair in enumerate(restored_pairs):
            assert any(not torch.equal(p, q) for p, q in zip(pair, before[i]))
            for p, q in zip(pair, pairs[i]):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            now, then = local_state(opt, pairs, i), local_state(restored_opt, restored_pairs, i)
            for key in now:
                torch.testing.assert_close(now[key], then[key], rtol=0, atol=0)

def test_refined_replay_scope_is_per_block(monkeypatch):
    from contextlib import contextmanager
    from fizgig.krea2 import refined_int4_runtime as rt

    dit = _tiny_dit(layers=3)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay"})
    latents, cond = _replay_inputs()
    original = rt.replay_scope
    entries = []

    @contextmanager
    def observed():
        assert rt._budget.get() is None
        with original():
            entries.append(rt._budget.get()[0])
            yield
        assert rt._budget.get() is None

    monkeypatch.setattr(rt, "replay_scope", observed)
    for refined in (False, True):
        dit._refined_int4 = refined
        driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(7))
        driver.backward_training_loss()
        assert len(entries) == (3 if refined else 0)
    assert entries == [rt.REPLAY_CACHE_MIB * 2**20] * 3
    assert rt._budget.get() is None


def test_exact_selective_state_rejects_bad_anchor_and_probe_phase():
    import copy

    dit, net = _selective_tiny_dit(layers=2)
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=3)
    state = driver.selective_state_dict(include_anchors=True)
    for mutation in ("missing", "nonfinite", "identity", "mask"):
        bad = copy.deepcopy(state)
        if mutation == "missing":
            bad["anchors"].pop("0")
        elif mutation == "nonfinite":
            bad["anchors"]["0"][0] = float("nan")
        elif mutation == "identity":
            bad["identity"] = []
        else:
            bad["active_blocks"] = [0]
        with pytest.raises(RuntimeError):
            driver.load_selective_state_dict(bad)
        assert driver.selective_active_blocks() == [0, 1]
        for i, anchor in driver._selective_anchor.items():
            assert torch.equal(anchor, state["anchors"][str(i)])

@pytest.mark.parametrize("reclaim", [False, True])
@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("execution", ["bf16", "fp16"])
def test_packed_q4_lora_with_real_global_replay_and_muon_me(reclaim, selective, batch, execution):
    """Small real Krea2 driver graph using the packed CPU reference backend."""
    from fizgig.krea2 import refined_int4_runtime as rt
    from fizgig.families.lora import LoRALinear, TRAINABLE
    from fizgig.training.optimizers import create_optimizer
    from fizgig.training.execution_precision import ExecutionPolicy, LossScaleTransaction

    torch.manual_seed(829)
    config = SingleMMDiTConfig(features=64, tdim=64, txtdim=64, heads=1,
                               multiplier=2, layers=2, patch=1, channels=2,
                               bias=True, txtlayers=1, txtheads=1, txtkvheads=1)
    dit = SingleStreamDiT(config, attn_mode="torch", split_attn=False).eval().requires_grad_(False)
    dit._refined_int4 = True
    params, packed = [], []
    for block in dit.blocks:
        base = block.mlp.gate
        m, n = base.out_features, base.in_features
        codes = torch.randint(4, 11, (m, n), dtype=torch.uint8)
        scales = torch.full((m, n//64), .015625, dtype=torch.bfloat16)
        payload = torch.cat(((codes[:, ::2] | (codes[:, 1::2] << 4)).flatten(),
                             scales.contiguous().view(torch.uint8).flatten()))
        rt.install(base, payload, {"codec": rt.NAME, "shape": [m,n], "group": 64}, backend="torch_fp16" if execution == "fp16" else "torch")
        packed.append((base, payload.clone()))
        layer = LoRALinear(base)
        layer.add(TRAINABLE, rank=4, alpha=4, trainable=True)
        torch.nn.init.normal_(layer.adapters[TRAINABLE][1].weight, std=.02)
        block.mlp.gate = layer
        params.extend(layer.adapters[TRAINABLE].parameters())
        rt.wrap_group(block.mlp)
    opt, label = create_optimizer("muon_me", params, .00045, "chunk_memory_mib=.01")
    assert label.startswith("muon_me")
    driver = Krea2Driver()
    driver.configure_execution(ExecutionPolicy(execution, execution))
    tx = LossScaleTransaction("cpu", init_scale=32.) if execution == "fp16" else None
    driver.set_options({"training_method": "global_replay",
                        "selective_block_check":"1" if selective else "0"})
    if selective:
        from types import SimpleNamespace
        net = SimpleNamespace(wrapped={f"blocks.{i}.mlp.gate":b.mlp.gate for i,b in enumerate(dit.blocks)})
        driver.configure_selective_global_replay(dit,net,warmup_updates=1,reactivate_every=3)
    latents = torch.randn(batch, 2, 4, 4)
    cond = {"hidden_states": torch.randn(batch, 3, 1, 64),
            "attention_mask": torch.tensor([[True, True, True]] * batch)}
    for seed in (1, 2, 3):
        opt.zero_grad(set_to_none=True)
        before = [p.detach().clone() for p in params]
        loss_fn = driver.training_loss if batch == 1 else driver.training_loss_batch
        loss, info = loss_fn(dit, latents, cond, torch.Generator().manual_seed(seed))
        assert driver._pending_block_local is not None and torch.isfinite(loss)
        driver.backward_training_loss(tx.replay_scale(loss) if tx else 1.)
        if tx:
            assert tx.prepare(opt)
        active = [p.requires_grad for p in params]
        assert all((p.grad is not None)==a for p,a in zip(params,active))
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        snapshot = driver.selective_snapshot_before_step()
        opt.step()
        if tx:
            tx.finish()
        driver.finish_selective_optimizer_step(snapshot)
        assert all(torch.isfinite(p).all() and (not torch.equal(p,q) if a else torch.equal(p,q))
                   for p,q,a in zip(params,before,active))
        for base, expected in packed:
            assert base.weight.grad is None and torch.equal(base.weight, expected)
        assert rt._budget.get() is None and rt._rotation.get() is None
        if reclaim:
            from fizgig.training import vram_reclaim
            before_values = [p.detach().clone() for p in params]
            before_state = {p:opt.state[p]["momentum_buffer"].clone() for p in params}
            res = vram_reclaim.reclaim(modules=(dit,),optimizers=(opt,),device="cpu",
                                      chunk_bytes=1024,probe_windows=False)
            assert res["bytes"] > 0
            assert all(torch.equal(p,v) for p,v in zip(params,before_values))
            assert all(torch.equal(opt.state[p]["momentum_buffer"],v) for p,v in before_state.items())
            assert all(torch.equal(base.weight,expected) for base,expected in packed)



@pytest.mark.parametrize("method,suspended", [("standard", False), ("global_replay", False),
    ("selective_global_replay_h2d", False), ("selective_global_replay_h2d", True)])
@pytest.mark.parametrize("accum,inputs", [
    (1, (2.,)), (4, (2., 6., 3., 5.)), (4, (2., 6.)), (4, (2., None, 6., None)),
])
@pytest.mark.parametrize("shared", [False, True], ids=["solo-clock", "shared-clock"])
def test_batch1_partial_accumulation_real_update(method, suspended, accum, inputs, shared):
    """Execute the real shared trainer update with real Standard/replay gradients.

    The tiny model supplies the backward paths; the extracted update closure
    exercises production ordering without a CUDA model, cache or filesystem run.
    """
    import ast
    import copy
    import logging
    from pathlib import Path
    from types import SimpleNamespace
    from fizgig.training.numerical_safety import checked_clip_grad_norm
    from fizgig.training.optimizers import owns_its_rate

    trainer = Path(__file__).resolve().parents[1] / "src/fizgig/families/train.py"
    tree = ast.parse(trainer.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_train_family")
    update = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == "_update")
    factory = ast.parse("def factory(pending):\n    _window_images = 0\n    return _update, lambda: pending\n")
    factory.body[0].body.insert(0, update)
    ast.fix_missing_locations(factory)

    torch.manual_seed(602)
    dit, net = _polora_lora_dit()
    reference = copy.deepcopy(dit)
    driver, direct = Krea2Driver(), Krea2Driver()
    if method != "standard":
        driver.set_options({"training_method": method})
    selective = method == "selective_global_replay_h2d"
    params = [p for p in dit.parameters() if p.requires_grad]
    expected_params = [p for p in reference.parameters() if p.requires_grad]
    if selective:
        driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=3)
        if suspended:
            # A non-probe update in the suspended window after the first probe.
            driver._selective_optimizer_steps = 1
            driver._selective_active = {0, 2}
            driver._set_selective_active_parameters()
            for block in (1, 3):
                for p in reference.blocks[block].mlp.gate.parameters():
                    p.requires_grad_(False)
        assert driver.selective_probe_due == (not suspended)
    a, b = torch.Generator().manual_seed(93), torch.Generator().manual_seed(93)
    actual_count = sum(x is not None for x in inputs)
    for weight in inputs:
        if weight is None:
            continue
        latents, cond = _replay_inputs()
        loss, _ = driver.training_loss(dit, latents, cond, a)
        target, _ = direct.training_loss(reference, latents, cond, b)
        if driver.global_replay:
            driver.backward_training_loss(weight / accum)
        else:
            (loss * weight / accum).backward()
        (target * weight / actual_count).backward()
    assert torch.equal(a.get_state(), b.get_state())

    # A suspended/no-gradient parameter must stay absent, not acquire a zero
    # tensor (which would advance optimizer state or apply weight decay).
    absent = torch.nn.Parameter(torch.ones(2))
    params.append(absent)
    before = absent.detach().clone()
    expected = [None if p.grad is None else p.grad.detach().clone() for p in expected_params]
    events = []
    opt = torch.optim.SGD(params, lr=.01)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.9)
    def check_mean(ps, max_norm, where):
        events.append("clip")
        assert ps[-1].grad is None
        for p, g in zip(ps, expected):
            if g is None:
                assert p.grad is None
            else:
                torch.testing.assert_close(p.grad, g, rtol=3e-2, atol=3e-3)
        return checked_clip_grad_norm(ps, max_norm, where)
    original_snapshot = driver.selective_snapshot_before_step
    def snapshot():
        if driver.selective_probe_due:
            events.append("probe")
        assert params[-1].grad is None
        return original_snapshot()
    driver.selective_snapshot_before_step = snapshot
    opt.register_step_pre_hook(lambda *_: events.append("step"))
    ns = dict(desc=SimpleNamespace(key="krea2"), bsz=1, ftr=None, slider=False, _batched_krea=False, _image_accum=False,
              network_type="lora", accum=accum, params=params, lr_acc=[1.] * actual_count,
              checked_clip_grad_norm=check_mean, max_grad_norm=0., global_step=actual_count,
              owns_its_rate=owns_its_rate, optimizer=opt, sf_weights=None, _polora=False, driver=driver,
              selective_global_replay=selective, vesper_candidate=False, selective_compensation=False,
              logger=logging.getLogger(__name__), require_finite_tensors=lambda *a: None,
              scheduler=scheduler, catching=[False], share_now=[{"epoch": 1} if shared else None],
              ema=SimpleNamespace(update=lambda: events.append("ema")))
    exec(compile(factory, str(trainer), "exec"), ns)
    flush, remaining = ns["factory"](actual_count)
    last_epoch = scheduler.last_epoch
    flush()
    assert remaining() == 0
    assert events == (["clip", "probe", "step", "ema"] if selective and not suspended else ["clip", "step", "ema"])
    # Shared updates use the external full-dataset clock, not the local flush.
    assert scheduler.last_epoch == last_epoch + (0 if shared else 1)
    assert absent.grad is None and torch.equal(absent, before)
    if selective:
        assert driver.selective_state_dict()["optimizer_steps"] == 1 + int(suspended)
        if suspended:
            assert all(p.grad is None for block in (1, 3) for p in driver._selective_params_by_block[block])



@pytest.mark.parametrize("batch", [1, 2, 3, 4, 6, 8])
def test_weighted_batch_replay_matches_standard(batch):
    import copy
    torch.manual_seed(911)
    dit = _tiny_dit(layers=2, patch=2)
    control = copy.deepcopy(dit)
    standard, replay = Krea2Driver(), Krea2Driver()
    replay.set_options({"training_method": "global_replay"})
    latents = torch.randn(batch, 2, 4, 4)
    cond = {"hidden_states": torch.randn(batch, 5, 1, 16),
            "attention_mask": torch.tensor([[True, i % 2 == 0, False, True, True]
                                             for i in range(batch)])}
    mask = torch.rand(batch, 1, 4, 4)
    if batch > 1:
        mask[0].zero_()
    weights = torch.linspace(.2, 1.4, batch) / batch
    if batch > 2:
        weights[1] = 0
    a = torch.Generator().manual_seed(789)
    b = torch.Generator().manual_seed(789)
    _, expected = standard.training_loss_batch(control, latents, cond, a, loss_mask=mask)
    _, observed = replay.training_loss_batch(dit, latents, cond, b, loss_mask=mask)
    assert torch.equal(a.get_state(), b.get_state())
    assert expected["ts"] == observed["ts"]
    torch.testing.assert_close(observed["per"], expected["per"].detach(), rtol=2e-3, atol=2e-3)
    (expected["per"] * weights).sum().backward()
    replay.backward_training_loss(coefficients=weights)
    assert replay._pending_block_local is None
    for actual, reference in zip(dit.parameters(), control.parameters()):
        if reference.grad is not None:
            torch.testing.assert_close(actual.grad, reference.grad, rtol=2e-2, atol=2e-3)
        else:
            assert actual.grad is None

def test_batched_replay_clears_failed_readout_and_discard():
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay"})
    dit = _tiny_dit()
    latents, cond = _replay_inputs()
    latents = latents.repeat(2, 1, 1, 1)
    cond = {k: v.repeat((2,) + (1,) * (v.ndim-1)) for k, v in cond.items()}
    gen = torch.Generator().manual_seed(101)
    driver.training_loss_batch(dit, latents, cond, gen)
    with pytest.raises(ValueError, match="coefficients"):
        driver.backward_training_loss(coefficients=[float("nan"), 1.])
    assert driver._pending_block_local is None
    driver.training_loss_batch(dit, latents, cond, gen)
    driver.discard_training_loss()
    assert driver._pending_block_local is None
    assert all(p.grad is None for p in dit.parameters())


@pytest.mark.parametrize("batch", [2, 4, 8])
def test_compact_vesper_updates_from_batched_replay(batch):
    from fizgig.training import vesper
    from fizgig.training.optimizers import create_optimizer, polora_pairs
    torch.manual_seed(328)
    dit, net = _polora_lora_dit()
    driver = Krea2Driver()
    driver.set_options({"training_method": "global_replay", "selective_block_check": "1"})
    driver.configure_selective_global_replay(dit, net, warmup_updates=1, reactivate_every=3)
    pairs = polora_pairs(net)
    opt, _ = create_optimizer("lora_tsd", pairs, .005, vesper.COMPACT_ARGS)
    opt.set_adapter_scales([1.] * len(pairs))
    assert opt.clips_internally
    latents = torch.randn(batch, 2, 4, 4)
    cond = {"hidden_states": torch.randn(batch, 3, 1, 16),
            "attention_mask": torch.ones(batch, 3, dtype=torch.bool)}
    for seed in (1, 2):
        opt.zero_grad(set_to_none=True)
        if seed == 2:
            driver._selective_active = {0, 2}
            driver._set_selective_active_parameters()
        active = set(driver.selective_active_blocks())
        before = [[p.detach().clone() for p in pair] for pair in pairs]
        loss, _ = driver.training_loss_batch(dit, latents, cond, torch.Generator().manual_seed(seed))
        assert torch.isfinite(loss)
        driver.backward_training_loss()
        for index, pair in enumerate(pairs):
            assert all((p.grad is not None) == (index in active) for p in pair)
        opt.step()
        for index, pair in enumerate(pairs):
            assert all(torch.isfinite(p).all() for p in pair)
            if index not in active:
                assert all(torch.equal(p, q) for p, q in zip(pair, before[index]))
        # This small graph exercises actual compact optimizer math, not the
        # 28-block dual-selector qualification gate of the production trainer.
        driver.finish_selective_optimizer_step(None)

def test_loss_watch_replay_coefficients_and_empty_retained_batch():
    from fizgig.families.loss_watch import Watch
    class FakeWatch:
        def is_excluded(self, keys):
            return keys == ["excluded"]
        def multiplier(self, keys):
            return 2.
    watch = object.__new__(Watch)
    watch.watch = FakeWatch()
    watch.reg = {"reg"}
    per = torch.tensor([2., 9., 4.], requires_grad=True)
    scaled, raw, kept, coeff = watch.weigh({"per": per}, ["image", "excluded", "reg"],
        {"reg"}, .25, coefficients=True)
    assert kept == [0, 2]
    assert coeff == [1., 0., .125]
    assert float(raw) == 3.
    scaled.backward()
    torch.testing.assert_close(per.grad, torch.tensor(coeff))
    assert watch.weigh({"per": torch.tensor([2.])}, ["excluded"], coefficients=True)[2:] == ([], [0.])
    assert watch.weigh({"per": torch.tensor([2.])}, ["image"], coefficients=True)[2:] == ([0], [2.])


def test_unequal_microbatch_window_uses_actual_retained_image_count():
    import copy
    torch.manual_seed(571)
    dit, net = _polora_lora_dit()
    control = copy.deepcopy(dit)
    replay, standard = Krea2Driver(), Krea2Driver()
    replay.set_options({"training_method":"global_replay"})
    generator_a = torch.Generator().manual_seed(101)
    generator_b = torch.Generator().manual_seed(101)
    count = 0
    objective = 0.
    # Unequal group sizes, including a singleton tail and one excluded image.
    for n, coeff in [(4, [1., 0., .4, 2.]), (1, [.7])]:
        latents = torch.randn(n, 2, 4, 4)
        cond = {"hidden_states": torch.randn(n, 3, 1, 16),
                "attention_mask": torch.ones(n, 3, dtype=torch.bool)}
        _, direct = standard.training_loss_batch(control, latents, cond, generator_a)
        replay.training_loss_batch(dit, latents, cond, generator_b)
        replay.backward_training_loss(coefficients=coeff)
        count += sum(w != 0 for w in coeff)
        objective = objective + (direct["per"] * torch.tensor(coeff)).sum()
    assert count == 4
    (objective / count).backward()
    for actual, reference in zip(dit.parameters(), control.parameters()):
        if reference.grad is not None:
            actual.grad.div_(count)
            torch.testing.assert_close(actual.grad, reference.grad, rtol=2e-2, atol=2e-3)
        else:
            assert actual.grad is None


@pytest.mark.parametrize("layers", [2, 28])
@pytest.mark.parametrize("masked", [False, True])
def test_fp16_reference_replay_matches_standard(layers, masked):
    import copy
    from fizgig.training.execution_precision import ExecutionPolicy, LossScaleTransaction
    torch.manual_seed(89)
    a = _tiny_dit(layers=layers)
    b = copy.deepcopy(a)
    direct, replay = Krea2Driver(), Krea2Driver()
    direct.configure_execution(ExecutionPolicy("fp16", "fp16"))
    replay.configure_execution(ExecutionPolicy("fp16", "fp16"))
    replay.set_options({"training_method": "global_replay"})
    pa = [p for p in a.parameters() if p.requires_grad]
    pb = [p for p in b.parameters() if p.requires_grad]
    oa, ob = torch.optim.AdamW(pa, lr=.001), torch.optim.AdamW(pb, lr=.001)
    ta, tb = LossScaleTransaction("cpu", init_scale=32.), LossScaleTransaction("cpu", init_scale=32.)
    latents = torch.randn(1, 2, 4, 4)
    cond = {"hidden_states": torch.randn(1, 3, 1, 16),
            "attention_mask": torch.tensor([[True, True, False]])}
    mask = torch.ones(1, 1, 4, 4) if masked else None
    if masked:
        mask[..., :2] = 0
    for seed in (11, 12):
        da, _ = direct.training_loss(a, latents, cond, torch.Generator().manual_seed(seed), loss_mask=mask)
        db, _ = replay.training_loss(b, latents, cond, torch.Generator().manual_seed(seed), loss_mask=mask)
        assert torch.isfinite(da) and torch.isfinite(db)
        assert torch.allclose(da, db, atol=2e-3, rtol=2e-3)
        ta.scale_loss(da/2).backward()
        replay.backward_training_loss(tb.replay_scale(db)/2)
    assert ta.prepare(oa) and tb.prepare(ob)
    for p, q in zip(pa, pb):
        assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()
        assert torch.allclose(p.grad, q.grad, atol=2e-3, rtol=2e-2)
    oa.step(); ob.step(); ta.finish(); tb.finish()
    assert all(torch.allclose(p, q, atol=2e-3, rtol=2e-2) for p, q in zip(pa, pb))
