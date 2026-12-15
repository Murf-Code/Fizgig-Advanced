import pytest
import torch

from fizgig.families.krea2 import KREA2
from fizgig.training.auto_swap import COOLDOWN, MARGIN, Search, WINDOW, place
from test_krea2_global_replay import _tiny_dit


def window(search, seconds, free=8*MARGIN):
    for _ in range(search.wait + WINDOW):
        reason = search.observe(seconds, free, MARGIN)
    return reason


def test_walk_back_and_cooldown():
    search = Search(16, 26)
    window(search, 3)
    assert search.count == 14
    search.observe(50, 0, MARGIN)
    assert search.count == 15
    search.observe(10, MARGIN-1, MARGIN)
    assert search.count == 16
    for _ in range(COOLDOWN):
        search.observe(3, 3*MARGIN, MARGIN)
        assert search.count == 16
    window(search, 3, 3*MARGIN)
    assert search.settled and search.best == 16


def test_slower_trial_refines_then_restores():
    search = Search(26, 26)
    window(search, 3)
    assert search.count == 24
    window(search, 4)
    assert search.count == 25
    window(search, 3.1)
    assert search.count == 26 and search.settled
    window(search, 3)
    assert search.count == 26


def test_hint_respects_headroom_and_bounds():
    search = Search(20, 26, hint=10)
    window(search, 4, 2*MARGIN)
    assert search.count == 19
    window(search, 3, MARGIN)
    assert search.settled and search.best == 19
    window(search, 10, 2*MARGIN)
    assert search.count == 20
    search = Search(26, 26)
    search.observe(1, 0, MARGIN)
    assert search.count == 26


@pytest.mark.parametrize("replay", [True, False])
def test_swap_round_trip_preserves_updates(replay):
    from fizgig.families.lora import FamilyLoRA
    from fizgig.training.muon_me import MuonME

    def run(counts):
        torch.manual_seed(100)
        driver = KREA2.load_driver()
        driver.set_options({"training_method": "global_replay" if replay else "standard"})
        model = _tiny_dit(layers=6).requires_grad_(False).train()
        device = torch.device("cpu")
        driver.enable_block_swap(model, 4, device, send_only=True)
        if not replay:
            driver.enable_gradient_checkpointing(model, True)
        net = FamilyLoRA(model, driver, device=device)
        net.add_trainable(2, 2, blocks={b.id for b in driver.block_map(model)[0].blocks})
        params = net.parameters()
        opt = MuonME(params, lr=.00045)
        cond = dict(hidden_states=torch.randn(3, 1, 16), attention_mask=torch.ones(3, dtype=torch.bool))
        for count in counts:
            opt.zero_grad(set_to_none=True)
            place(driver, model, params, count, device)
            loss, _ = driver.training_loss(model, torch.randn(1, 2, 4, 4), cond, torch.Generator().manual_seed(123))
            if replay:
                driver.backward_training_loss()
            else:
                loss.backward()
            opt.step()
        return [p.detach().clone() for p in params]
    expected = run([4, 4, 4, 4])
    actual = run([4, 3, 2, 4])
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, atol=0, rtol=0)


@pytest.mark.parametrize("option,expected", [("Auto (detect from GPU)", "-1"), ("15", "15"),
                                              ("Auto (adaptive, experimental)", "-1")])
def test_launch(tmp_path, option, expected):
    from fizgig.families import form, launch

    row = next(r for s in form.form(KREA2)["sections"] for r in s["rows"] if r["key"] == "BLOCKS_SWAP")
    assert option in row["choices"]
    settings = dict(form.DEFAULTS, BLOCKS_SWAP=option, LORA_NAME="test", MAX_TRAIN_EPOCHS="2",
                    LORA_OUTPUT_DIR=str(tmp_path), DATASET_CONFIG="d.toml")
    models = {m.pref_key: m.pref_key + ".safetensors" for m in KREA2.model_files}
    inputs = form.inputs(KREA2, settings, models=models, python="python", repo_dir=str(tmp_path),
                         image_folder="", cache_root=str(tmp_path), samples_dir=str(tmp_path))
    cmd = launch.train_command(KREA2, inputs, launch.LaunchPlan())
    assert cmd[cmd.index("--blocks_to_swap")+1] == expected
    assert ("--adaptive_swap" in cmd) == (option == launch.ADAPTIVE_SWAP)


def test_resolution_preview_and_history(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from fizgig.training import auto_swap

    monkeypatch.setattr(auto_swap.user_data, "USER_DATA", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(name="gpu", total_memory=20))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4*MARGIN, 12*MARGIN))
    monkeypatch.setattr(auto_swap, "place", lambda driver, model, params, count, device:
                        setattr(model, "blocks_to_swap", count))
    model = SimpleNamespace(blocks_to_swap=26, offloader=SimpleNamespace(cpu_flat={0: torch.zeros(1)}, B=2))
    driver = SimpleNamespace(max_blocks_to_swap=lambda model: 26)
    params = [torch.zeros(1)]
    clock = iter(range(100))
    monkeypatch.setattr(auto_swap, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    auto = auto_swap.AutoSwap(driver, model, params, ["int8"], print)
    for _ in range(19):
        auto.begin((1, 16, 64, 64))
        auto.finish()
    assert auto.saved[auto.key] == 26
    auto.begin((1, 16, 128, 128))
    assert len(auto.searches) == 2
    assert model.blocks_to_swap == 26
    model.blocks_to_swap = 20
    auto.preview()
    assert model.blocks_to_swap == 26
    assert auto_swap.AutoSwap(driver, model, params, ["int8"], print).saved == auto.saved
    assert not auto_swap.AutoSwap(driver, model, params, ["bf16"], print).saved


def test_spill_during_warmup_steps_back_immediately():
    search = Search(16, 26)
    window(search, 4.)
    assert search.count == 14
    assert search.observe(55., MARGIN + 1000, MARGIN) == "slow step under memory pressure"
    assert search.count == 15


def test_post_reclaim_rechecks_both_directions():
    from types import SimpleNamespace
    from fizgig.training.auto_swap import AutoSwap, RECLAIM_SETTLE

    auto = AutoSwap.__new__(AutoSwap)
    auto.maximum = auto.start = 26
    auto.model = SimpleNamespace(blocks_to_swap=18)
    auto.log = lambda message: None
    auto.active = Search(16, 26, best=18, samples=[50.], settled=True, wait=32)
    auto.searches = {"small": auto.active, "large": Search(21, 26)}
    auto.reclaimed()
    small = auto.searches["small"]
    assert small.count == 18 and not small.samples
    assert auto.searches["large"].count == 26
    for _ in range(RECLAIM_SETTLE + WINDOW - 1):
        small.observe(2., 2*MARGIN, MARGIN)
        assert small.count == 18
    small.observe(2., 2*MARGIN, MARGIN)
    assert small.count == 17
    auto.active = small
    auto.reclaimed()
    small = auto.searches["small"]
    small.observe(10., MARGIN-1, MARGIN)
    assert small.count == 19


def test_more_vram_reopens_a_settled_search():
    search = Search(18, 26)
    window(search, 3., MARGIN + 5)
    assert search.settled
    window(search, 3., 2*MARGIN)
    assert search.count == 17
