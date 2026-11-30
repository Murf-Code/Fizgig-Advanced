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


def test_checkpoint_next_noise_and_item_match(tmp_path):
    from types import SimpleNamespace
    from fizgig.families.lora import FamilyLoRA
    def adapter():
        model = torch.nn.ModuleDict({name: torch.nn.Linear(4, 4) for name in ('left', 'right')})
        model.requires_grad_(False)
        fmt = SimpleNamespace(file_prefix='', kohya=False, down='down', up='up',
                              alpha_key='{prefix}.alpha', save_fused=False)
        driver = SimpleNamespace(description=SimpleNamespace(lora=fmt),
                                 lora_target_names=lambda _: ('left', 'right'))
        net = FamilyLoRA(model, driver)
        net.add_trainable(2, 2)
        return net
    from fizgig.training.muon_me import MuonME
    from fizgig.families import train
    from fizgig.training.epoch_order import generator_for_epoch, check_prefix
    g = torch.Generator().manual_seed(42)
    net = adapter()
    opt = MuonME(net.parameters())
    def batches():
        sampler = torch.Generator()
        generator_for_epoch(sampler, 23, 3)
        ds = [{"item_keys": [str(i)]} for i in range(17)]
        return Prefetch(DataLoader(ds, batch_size=1, shuffle=True, generator=sampler,
                                   collate_fn=lambda xs: xs[0]), enabled=True)
    it = iter(batches())
    prefix = [[list(train._batch_key(next(it), i)), .1] for i in range(5)]
    torch.rand(9, generator=g)
    saved = train._save_state(str(tmp_path), "run", net, opt,
        epoch=3, global_step=5, arch_id="test", training_generator=g)
    expected_random = torch.rand(9, generator=g)
    expected_item = train._batch_key(next(it), 5)
    it.close()
    _, _, meta = train._load_state(saved, net, opt, "cpu", "test")
    resumed = torch.Generator().set_state(meta["_training_generator_state"])
    assert torch.equal(torch.rand(9, generator=resumed), expected_random)
    it = iter(batches())
    for i in range(5):
        assert check_prefix(train._batch_key(next(it), i), i, prefix)
    assert train._batch_key(next(it), 5) == expected_item
    it.close()


@pytest.mark.parametrize("epoch", [0, 3])
def test_staged_stream_replays_wrapped_low_batches(epoch):
    import random
    from fizgig.families.train import _batch_key
    from fizgig.training.epoch_order import start_low_epoch, mark_low_batch
    high = [{"item_keys": [str(i)]} for i in range(19)]
    low = [{"item_keys": [str(i)]} for i in range(3)]
    def sequence():
        hg, lg = torch.Generator(), torch.Generator()
        generator_for_epoch(hg, 42, epoch)
        start_low_epoch(lg, 42, epoch)
        full = DataLoader(high, batch_size=1, shuffle=True, generator=hg, collate_fn=lambda xs: xs[0])
        small = DataLoader(low, batch_size=1, shuffle=True, generator=lg, collate_fn=lambda xs: xs[0])
        it = iter(small)
        for i, batch in enumerate(full):
            if random.Random((epoch + 1) * 100003 + i).random() < .8:
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(small)
                    batch = next(it)
                batch = mark_low_batch(batch)
            yield _batch_key(batch, i)
    expected = list(sequence())
    torch.rand(99)
    actual = list(sequence())
    assert actual == expected
    assert sum(k[0] == "#low-resolution" for k in actual) > len(low)
    saved = [[list(k), .1] for k in expected[:7]]
    assert all(check_prefix(k, i, saved) for i,k in enumerate(actual[:7]))
    assert _batch_key(high[0], 0) != _batch_key(mark_low_batch(high[0]), 0)


def test_live_pool_requires_epoch_boundary():
    from types import SimpleNamespace
    from fizgig.training.epoch_order import has_live_schedule
    manager = SimpleNamespace(live_pools={})
    group = SimpleNamespace(datasets=[SimpleNamespace(batch_manager=manager)])
    assert not has_live_schedule(group)
    manager.live_pools[(512,512)] = [object()]
    assert has_live_schedule(group)
    assert not has_live_schedule(None)


def test_stage_contract_detects_low_layout_and_schedule_changes():
    from types import SimpleNamespace
    from fizgig.training.epoch_order import contract, staged_contract
    def group(key):
        res = (512, 512)
        bm = SimpleNamespace(batch_size=1, buckets={res: [SimpleNamespace(item_key=key)]},
                             bucket_resos=[res], bucket_batch_indices=[(res, 0)], quota_mode=None)
        return SimpleNamespace(datasets=[SimpleNamespace(seed=13, batch_manager=bm)])
    high = contract(group("full"), 42)
    saved = staged_contract(high, group("low"), 42, until=.4, blend=.2, epochs=8)
    assert saved == staged_contract(high, group("low"), 42, until=.4, blend=.2, epochs=8)
    assert saved != staged_contract(high, group("other"), 42, until=.4, blend=.2, epochs=8)
    assert saved != staged_contract(high, group("low"), 42, until=.4, blend=.2, epochs=9)


def test_sol_staged_rng_restored_before_first_new_low_batch():
    import random
    from types import SimpleNamespace
    from fizgig.dataset import image_dataset
    from fizgig.training.state_safety import capture_global_rng, restore_global_rng
    from fizgig.training.epoch_order import restore_before_next_batch
    original = capture_global_rng()
    try:
        class Manager:
            def shuffle(self, rng):
                a = list(range(5))
                rng.shuffle(a)
            def __getitem__(self, i):
                return {"item_keys": [f"same-image-{i}"]}
        def ds(seed):
            value = image_dataset.ImageDataset.__new__(image_dataset.ImageDataset)
            value.shared_epoch, value.seed, value.current_epoch = SimpleNamespace(value=1), seed, 0
            value.batch_manager = Manager()
            return value
        main, low = ds(101), ds(709)
        main[0]
        random.random()
        saved = capture_global_rng()
        low[0]
        expected = random.random()
        main, low = ds(101), ds(709)
        def batches():
            yield main[0]
            yield low[0]
        it = restore_before_next_batch(batches(), 1, saved)
        next(it)
        next(it)
        assert random.random() == expected
        it.close()
    finally:
        restore_global_rng(original)
