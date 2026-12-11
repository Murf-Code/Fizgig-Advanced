"""Edited-caption cache checks, adapted from upstream Fizgig #423."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fizgig.scripts import cache_text


class _DS:
    def __init__(self, items):
        self.items = items

    def retrieve_text_encoder_output_cache_batches(self, workers):
        yield self.items


@pytest.mark.parametrize("custom", [False, True])
def test_skip_existing_preserves_only_matching_cache(tmp_path, custom):
    items = []
    for name, cached, now in (("changed", "left", "right"),
                              ("same", "same", "same"),
                              ("wrong_encoder", "same", "same")):
        path = str(tmp_path / (name + ".safetensors"))
        save_file({"x": torch.zeros(1)}, path, metadata={"caption1": cached})
        items.append(SimpleNamespace(text_encoder_output_cache_path=path, caption=now, item_key=name))
    items.append(SimpleNamespace(text_encoder_output_cache_path=str(tmp_path / "new.safetensors"),
                                 caption="new", item_key="new"))
    existing = [{it.text_encoder_output_cache_path for it in items[:-1]}]
    seen = [set()]
    encoded = []
    args = SimpleNamespace(skip_existing=True, batch_size=None, num_workers=1)
    if custom:
        # The shared family callback remains authoritative, including encoder checks.
        args.text_matches = lambda path, caption: (
            "wrong_encoder" not in path and cache_text._caption_matches(path, caption))
    cache_text.process_batches(args, [_DS(items)], existing, seen,
                               lambda batch: encoded.extend(it.item_key for it in batch))
    assert sorted(encoded) == (["changed", "new", "wrong_encoder"] if custom else ["changed", "new"])
    assert seen[0] == {it.text_encoder_output_cache_path for it in items}


def test_missing_or_invalid_metadata_is_not_a_cache_hit(tmp_path):
    path = str(tmp_path / "cache.safetensors")
    assert not cache_text._caption_matches(path, "caption")
    save_file({"x": torch.zeros(1)}, path)
    assert not cache_text._caption_matches(path, "caption")
    (tmp_path / "cache.safetensors").write_bytes(b"invalid")
    assert not cache_text._caption_matches(path, "caption")
