"""Source-derived phase model tests; no GPU required."""
import pytest
from fizgig.families import calibration_dec9 as c

GPU = "NVIDIA GeForce RTX 4070 Ti"
inventory = [("blocks.%d.test%d" % (i,j), (1536,6144)) for i in range(28) for j in range(8)]
RUN = dict(network_type="lora", network_dim=32, optimizer_type="muon_me",
           global_replay=True, compile_blocks="off", preview_mp=.589824, ema_decay=.98)
ANCHOR = {"gpu_main_weights_gib": .4295654296875}

def profile(**changes):
    return c.krea2_profile({**RUN,**changes}, inventory, .984064, 1, GPU, 11.99, previews=True)

def phase(p, swap=26, precision="refined_int4"):
    return c.krea2_phases(p, precision, swap,
        {"gpu_main_weights_gib": ANCHOR["gpu_main_weights_gib"] + (26-swap)*.2147827}, ANCHOR)

def test_phase_memory_reference_and_healthy_optimizers():
    got = phase(profile())
    assert got["allocator_train"] == 6.90625
    assert got["train"] == pytest.approx(6.90625 + 1.10)
    assert got["preview"] < got["train"]
    assert got["load"] < got["train"]
    for cap in (512, 1024):
        soap = phase(profile(optimizer_type="puresoap", optimizer_args=f"max_precond_dim={cap}"))
        assert soap["allocator_train"] == pytest.approx(7.43359375)
        assert phase(profile(optimizer_type="puresoap", optimizer_args=f"max_precond_dim={cap}"),24)["train"] + .3 < 10.8
    for cap in (1536,2048,3072):
        assert profile(optimizer_type="puresoap",optimizer_args=f"max_precond_dim={cap}") is None
    assert profile(optimizer_type="came") is None
    assert phase(profile(optimizer_type="polora"))["allocator_train"] == phase(profile(optimizer_type="polaris_me"))["allocator_train"]
    assert phase(profile(optimizer_type="adamw8bit"))["train"] < got["train"]
    assert phase(profile(ema_on_cpu=True))["train"] < got["train"]
    assert phase(profile(ema_decay=0))["train"] == phase(profile(ema_on_cpu=True))["train"]
    assert phase(profile(network_dim=8))["train"] < phase(profile(network_dim=16))["train"] < got["train"]
    assert phase(profile(network_dim=64))["train"] > got["train"]
    assert phase(profile(),24)["allocator_train"] == pytest.approx(7.5859375)
    assert phase(profile(),22)["allocator_train"] == pytest.approx(8.02734375)
    assert phase(profile(),18)["allocator_train"] == pytest.approx(8.91015625)
    assert phase(profile(),17) is None

def test_default_reclaim_preference_keeps_normal_phase_reference():
    ordinary = phase(profile())
    assert phase(profile(auto_reclaim=True)) == ordinary
    assert phase(profile(auto_reclaim=False)) == ordinary
    assert phase(profile(optimizer_args="chunk_memory_mib=128 auto_memory_budget=False")) == ordinary
    assert profile(optimizer_args="chunk_memory_mib=256") is None
    assert profile(optimizer_args="auto_memory_budget=True") is None
    rejected, why = c.krea2_profile_assessment(
        {**RUN, "compile_blocks": "on"}, inventory, .984064, 1, GPU, 11.99, previews=True)
    assert rejected is None and "compiled" in why


def test_resolution_and_batch_phases():
    def at(mp,b=1):
        return phase(c.krea2_profile(RUN,inventory,mp,b,GPU,11.99,previews=True))
    low, mid, high = at(.246016),at(.495616),at(.984064)
    assert low["allocator_train"] == pytest.approx(5.16015625)
    assert low["train"] < mid["train"] < high["train"]
    assert low["preview"] == high["preview"]
    assert at(.984064,2)["allocator_train"] >= 9.363
    stress = at(.984064,4)
    assert stress["allocator_train"] >= 14.375
    assert stress["batch_paging_risk"]
    assert at(.984064,2)["preview"] == high["preview"]

def test_scope_and_anima_two_points():
    assert c.krea2_profile(RUN,inventory,.984064,1,"RTX 3090",24.,previews=True) is None
    assert profile(compile_blocks="on") is None
    assert profile(context_lora_path="other") is None
    assert profile(optimizer_type="adamw",optimizer_args="weight_decay=.2") is None
    anima = dict(portable_reference_ordinary=True, optimizer_type="adamw8bit",
                 network_dim=16, compile_blocks="off", ema_decay=.98, preview_mp=1.048576)
    def a(r,mp):
        return c.anima_phases(r,"int8",0,mp,1,GPU,11.99,previews=True)
    assert a(anima,.495616)["allocator_train"] == pytest.approx(3.470703125)
    assert a({**anima,"network_dim":32},.984064)["allocator_train"] == 4.59375
    assert a(anima,.984064) is None


def test_pressure_warning_without_validation():
    from fizgig.training.slow_step import AllocatorPressureWatch
    w = AllocatorPressureWatch(11.99,4,26,26)
    assert w.observe(9.36,8.0,17.5) is None
    assert w.observe(14.375,12.0096,657.47) is None
    assert w.observe(9.36,8.0,17.5) is None
    assert w.observe(14.375,12.0096,657.47) is None
    msg = w.observe(14.375,12.0096,657.47)
    assert "Possible system RAM spill" in msg and "reduce batch size" in msg
    assert w.observe(14.375,12.0096,657.47) is None


def test_vesper_calibration_uses_canonical_recipe():
    from fizgig.training import vesper
    from fizgig.families import form, registry
    short = dict(OPTIMIZER_TYPE="lora_tsd", OPTIMIZER_ARGS="research_r13=compact budget=snr_inv",
                 LEARNING_RATE="0.0004", LORA_NAME="vcal-8919752a0104-008-krea2-optimizer-lora_tsd")
    tagged = {**short,"__vram_calibration":"8919752a0104:8"}
    corrected = vesper.normalize_calibration_case(tagged)
    assert corrected["OPTIMIZER_ARGS"] == vesper.COMPACT_ARGS
    assert corrected["LEARNING_RATE"] == "0.0004"
    assert vesper.normalize_calibration_case(short) is short
    resumed = {**tagged,"RESUME_TRAINING":"checkpoint"}
    assert vesper.normalize_calibration_case(resumed) is resumed
    assert not vesper.recipe_problems(args=corrected["OPTIMIZER_ARGS"],selective=True,
        compensation=False,finetune=False,accumulation=1,rate=corrected["LEARNING_RATE"],ema=.98,
        adaptive=False,per_image=False,recaption=False,early_stop=False,staged=False)
    inputs = form.inputs(registry.get("krea2"),tagged,models={},python="python",repo_dir=".",
        image_folder="synthetic",cache_root="cache",samples_dir="samples")
    assert inputs["OPTIMIZER_ARGS"] == vesper.COMPACT_ARGS
    assert inputs["LEARNING_RATE"] == .0004
