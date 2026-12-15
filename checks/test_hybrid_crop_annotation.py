from fizgig.dataset.crop_captions import CropCaptions
from fizgig.dataset import wd_tagger


def test_crop_tag_edits_keep_prose():
    raw = "trigger, wolf, blue eyes, forest, full body view in forest\n\nA wolf stands in a forest."
    cap = CropCaptions(closeup=True, drop=["forest", "full body view in forest"])
    result, dropped, added = cap.caption_for(raw, None)
    assert result == "trigger, wolf, blue eyes, close-up\n\nA wolf stands in a forest."
    assert dropped == ["forest", "full body view in forest"]
    assert added == ["close-up"]


def test_visual_trim_preserves_prose():
    raw = "wolf, blue eyes, forest\nA wolf stands in a forest."
    result, dropped = wd_tagger.trim(raw, {"blue eyes": 1, "forest": 0},
                                    {"blue eyes": wd_tagger.GENERAL, "forest": wd_tagger.GENERAL})
    assert result == "wolf, blue eyes\nA wolf stands in a forest."
    assert dropped == ["forest"]
