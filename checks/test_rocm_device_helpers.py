"""Device identity and feature dispatch on mocked ROCm and NVIDIA builds."""
from types import SimpleNamespace
import pytest
import torch
from fizgig.utils import gpu_backend, device
from fizgig.krea2 import device_utils


@pytest.mark.parametrize("version,tag,expected", [
    ({"hip":"7.0"},"2.9",True), ({"rocm":"7.2"},"2.10",True),
    ({},"2.10+rocm7.2",True), ({"cuda":"13.0"},"2.10+cu130",False),
    ({},"2.10+cpu",False)])
def test_backend_build_identity(version,tag,expected):
    assert gpu_backend.is_rocm_build(SimpleNamespace(version=SimpleNamespace(**version),
                                                      __version__=tag)) is expected


@pytest.mark.parametrize("rocm", [False,True])
def test_fp8_nvidia_capability_never_used_on_rocm(monkeypatch,rocm):
    monkeypatch.setattr(gpu_backend,"is_rocm_build",lambda _:rocm)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    calls=[]
    monkeypatch.setattr(torch.cuda,"get_device_capability",lambda i:(calls.append(i) or (9,0)))
    assert not device.fp8_scaled_mm_supported("cpu")
    assert device.fp8_scaled_mm_supported("cuda:1") is not rocm
    assert calls == ([] if rocm else [1])


@pytest.mark.parametrize("selected,explicit",[(1,None),(1,"cuda"),(1,"cuda:0"),(0,"cuda:2")])
def test_memory_budget_and_cap_follow_selected_device(monkeypatch,selected,explicit):
    monkeypatch.setattr(torch.cuda,"current_device",lambda:selected)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    calls=[]
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda i:(calls.append(("info",i)) or (10*10**9,20*10**9)))
    monkeypatch.setattr(torch.cuda,"set_per_process_memory_fraction",lambda f,i:calls.append(("cap",i)))
    monkeypatch.setenv("FIZGIG_SIM_VRAM_GB","16")
    expected = selected if explicit in (None,"cuda") else int(explicit[-1])
    assert device.plannable_free_vram(explicit) == pytest.approx(5.92)
    device.apply_sim_vram_cap(explicit)
    assert calls == [("info",expected),("info",expected),("cap",expected)]


@pytest.mark.parametrize("module",[device,device_utils])
def test_sync_respects_explicit_device(monkeypatch,module):
    calls=[]
    monkeypatch.setattr(torch.cuda,"synchronize",lambda d:calls.append(d))
    module.synchronize_device("cuda:1")
    assert calls == [torch.device("cuda:1")]


def test_amd_does_not_use_nvml(monkeypatch):
    monkeypatch.setattr(gpu_backend,"is_rocm_build",lambda _:True)
    monkeypatch.setattr(torch.cuda,"get_device_properties",lambda _:pytest.fail("NVML device lookup on AMD"))
    assert device.card_free_vram_gb() is None


@pytest.mark.parametrize("rocm", [False, True])
def test_host_pinning_uses_selected_device_and_backend_signature(monkeypatch, rocm):
    from contextlib import contextmanager
    calls = []
    @contextmanager
    def select(target):
        calls.append(("enter", target))
        yield
        calls.append(("exit", target))
    class Host:
        def pin_memory(self, **kw):
            calls.append(("pin", kw))
            return self
    monkeypatch.setattr(gpu_backend, "is_rocm_build", lambda _: rocm)
    monkeypatch.setattr(torch.cuda, "device", select)
    host = Host()
    assert device.pin_host_tensor(host, "cuda:1") is host
    target = torch.device("cuda:1")
    assert calls == ([("enter", target), ("pin", {}), ("exit", target)] if rocm
                     else [("pin", {"device": target})])
