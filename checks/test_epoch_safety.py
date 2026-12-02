from unittest.mock import patch
import pytest
import torch
from fizgig.training.epoch_safety import TransactionalEMA, restore_all


@pytest.mark.parametrize("fail", [1, 2, 3, 4])
def test_ema_partial_entry_rollback(fail):
    net = torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.Linear(4,2))
    ema = TransactionalEMA(net, .98)
    raw = [p.detach().clone() for p in ema.params]
    ema.shadow = [p.detach().clone()+1 for p in ema.params]
    copy = torch.Tensor.copy_
    calls = [0]
    def injected(p, *args, **kwargs):
        calls[0] += 1
        if calls[0] == fail:
            raise RuntimeError("injected entry failure")
        return copy(p, *args, **kwargs)
    with patch.object(torch.Tensor, "copy_", injected):
        with pytest.raises(RuntimeError, match="injected entry failure"):
            ema.swap_in()
    ema.assert_raw()
    assert all(torch.equal(p, b) for p,b in zip(ema.params, raw))


def test_nesting_and_restoration_failure():
    net = torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.Linear(4,2))
    ema = TransactionalEMA(net, .98)
    ema.swap_in()
    with pytest.raises(RuntimeError):
        ema.swap_in()
    ema.swap_out()
    ema.assert_raw()
    ema.swap_in()
    copy = torch.Tensor.copy_
    calls = [0]
    def injected(p, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("injected restore failure")
        return copy(p, *args, **kwargs)
    with patch.object(torch.Tensor, "copy_", injected):
        with pytest.raises(RuntimeError, match="boundary restoration failed"):
            ema.swap_out()
    assert calls[0] == 4 and ema.poisoned
    with pytest.raises(RuntimeError):
        ema.update()


def test_cleanup_attempts_all():
    calls = []
    def fail():
        calls.append(1)
        raise ValueError("injected")
    with pytest.raises(RuntimeError):
        restore_all([("first", fail), ("second", lambda: calls.append(2))])
    assert calls == [1,2]


def test_ring_uncertain_transfer_fails_closed():
    from fizgig.krea2.offloading import LoRAStreamOffloader
    # Exercise actual load path with a copy that writes bytes then raises.
    from types import SimpleNamespace
    off = LoRAStreamOffloader.__new__(LoRAStreamOffloader)
    off.strict_epoch_safety = True
    off.epoch_ring_poisoned = False
    off.stream_idx = [0,1]
    off.in_slot = [0]
    off.ring_flat = [torch.zeros(8, dtype=torch.uint8)]
    off.cpu_flat = {1: torch.ones(8, dtype=torch.uint8)}
    off.cpu_master = {0: []}
    off.ring_param = [[]]
    off.free_event = [None]
    off._bind = lambda *args: None
    def broken(key, dst, src, event):
        dst.copy_(src)
        raise RuntimeError("injected DMA error")
    off.copier = SimpleNamespace(submit=broken)
    with pytest.raises(RuntimeError, match="injected DMA error"):
        off._load(1,0)
    assert off.epoch_ring_poisoned and off.in_slot == [None]
    with pytest.raises(RuntimeError, match="ownership uncertain"):
        off._load(0,0)
    with pytest.raises(RuntimeError, match="ownership uncertain"):
        off.fence_epoch_ring()


@pytest.mark.parametrize("fault",["render","vae_cleanup","swap_restore","ema_entry","ema_restore","decode_park"])
def test_ordinary_preview_transaction(tmp_path, fault):
    from types import SimpleNamespace
    from fizgig.families import train
    from fizgig.training.epoch_safety import RestorationError
    net=torch.nn.Sequential(torch.nn.Linear(2,2,bias=False),torch.nn.Linear(2,2,bias=False))
    ema=TransactionalEMA(net,.98)
    raw=[p.detach().clone() for p in ema.params]
    ema.shadow=[p.detach().clone()+1 for p in ema.params]
    flags=dict(adapter=True,inference=False,fences=0)
    net.set_enabled=lambda name,on:flags.update(adapter=on)
    dit=torch.nn.Linear(2,2)
    dit.offloader=SimpleNamespace(strict_epoch_safety=False,
        fence_epoch_ring=lambda:flags.update(fences=flags["fences"]+1))
    class VAE(torch.nn.Module):
        def clear_cache(self):
            if fault=="vae_cleanup":
                raise RuntimeError("cache cleanup injected")
    def mode(model,inference):
        flags["inference"]=inference
        if fault=="swap_restore" and not inference:
            raise RuntimeError("swap restore injected")
    def decode(*args):
        if fault=="render":
            raise RuntimeError("decode injected")
        return None
    def park(*args):
        if fault=="decode_park":
            raise RuntimeError("park injected")
    driver=SimpleNamespace(block_swap_mode=mode,generate=lambda *a,**k:torch.zeros(1),
        park_for=park,decode=decode,save_preview=lambda image,path:[path])
    copy=torch.Tensor.copy_
    calls=[0]
    def injected(p,*args,**kwargs):
        if any(p is q for q in ema.params):
            calls[0]+=1
            if (fault=="ema_entry" and calls[0]==2) or (fault=="ema_restore" and calls[0]==3):
                raise RuntimeError("EMA injected")
        return copy(p,*args,**kwargs)
    fatal=fault in ("vae_cleanup","swap_restore","ema_restore","decode_park")
    with patch.object(torch.Tensor,"copy_",injected),patch.object(train,"_preview_vram",lambda *a,**k:None):
        with pytest.raises(RestorationError if fatal else RuntimeError) as err:
            train._render_previews(driver,dit,net,VAE(),[{}],str(tmp_path),0,
                output_name="ordinary",steps=1,cfg=1.,neg=None,width=32,height=32,
                seed=1234,ema=ema,swapped=True,park_vae=True)
    assert isinstance(err.value,RestorationError)==fatal
    assert dit.training and flags["adapter"] and not flags["inference"] and flags["fences"]>0
    if fault=="ema_restore":
        assert ema.poisoned
        with pytest.raises(RestorationError):
            ema.assert_raw()
        assert torch.equal(ema.params[1],raw[1])
    else:
        ema.assert_raw()
        assert all(torch.equal(p,b) for p,b in zip(ema.params,raw))
    if not fatal:
        assert dit.offloader.strict_epoch_safety is False


@pytest.mark.parametrize("fatal",[False,True])
def test_ordinary_wrapper_only_skips_recoverable_preview(fatal):
    import ast,logging,gc
    from pathlib import Path
    from types import SimpleNamespace
    from fizgig.training.epoch_safety import RestorationError
    path=Path(__file__).resolve().parents[1]/"src/fizgig/families/train.py"
    tree=ast.parse(path.read_text(encoding="utf8"))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_run_memory_preview")
    def broken(*args):
        raise RestorationError("unsafe restore") if fatal else RuntimeError("render failed")
    env=dict(strict_epoch=False,desc=SimpleNamespace(preview_park_optimizer=False),
        optimizer=None,ema=None,torch=torch,device="cpu",gc=gc,
        previews_off=[False],logger=logging.getLogger("preview-test"),
        _previews=broken,RestorationError=RestorationError,restore_all=restore_all)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)
    if fatal:
        with pytest.raises(RestorationError):
            env["_run_memory_preview"](1)
        assert not env["previews_off"][0]
    else:
        env["_run_memory_preview"](1)
        assert env["previews_off"][0]


@pytest.mark.parametrize("fatal",[False,True])
def test_ordinary_validation_only_skips_recoverable_failure(fatal):
    from types import SimpleNamespace
    from fizgig.training.val_loss import FixedValidation,run_or_skip
    from fizgig.training.epoch_safety import RestorationError
    dit=torch.nn.Linear(1,1)
    dit.offloader=SimpleNamespace(strict_epoch_safety=False,fence_epoch_ring=lambda:None)
    validator=FixedValidation(["a"],images=1)
    validator.offer({"item_keys":["a"],"latents":torch.ones(1,1)})
    def mode(_,inference):
        if fatal and not inference:
            raise RuntimeError("injected restore")
    def loss(*args,**kwargs):
        torch.rand(1)
        raise RuntimeError("injected evaluation")
    driver=SimpleNamespace(block_swap_mode=mode,batch_cond=lambda *a:None,training_loss=loss)
    rng=torch.get_rng_state().clone()
    if fatal:
        with pytest.raises(RestorationError,match="validation H2D mode"):
            run_or_skip(validator,driver,dit,"cpu",swapped=True)
    else:
        assert run_or_skip(validator,driver,dit,"cpu",swapped=True)==(None,True)
        assert not dit.offloader.strict_epoch_safety
    assert dit.training and torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize("fatal",[False,True])
def test_early_stop_best_export_only_skips_recoverable_error(fatal):
    import ast,logging
    from pathlib import Path
    from types import SimpleNamespace
    from fizgig.training.epoch_safety import RestorationError
    path=Path(__file__).resolve().parents[1]/"src/fizgig/families/train.py"
    tree=ast.parse(path.read_text(encoding="utf8"))
    node,=[n for n in ast.walk(tree) if isinstance(n,ast.Try)
           and any(isinstance(x,ast.Call) and ast.unparse(x.func)=="save_lora"
                   and x.args and ast.unparse(x.args[0])=="best_path" for x in ast.walk(n))
           and any(isinstance(x,ast.Constant) and isinstance(x.value,str) and "[early stop] couldn't keep" in x.value
                   for h in n.handlers for x in ast.walk(h))]
    def save(*args):
        raise RestorationError("uncertain EMA restoration") if fatal else OSError("disk full")
    env=dict(save_lora=save,best_path="unused",epoch_no=1,es=SimpleNamespace(best_saved=False),
             RestorationError=RestorationError,logger=logging.getLogger("early-stop-test"))
    code=compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec")
    if fatal:
        with pytest.raises(RestorationError,match="uncertain EMA"):
            exec(code,env)
    else:
        exec(code,env)
    assert not env["es"].best_saved


@pytest.mark.parametrize("decay",[0.,.98,"short"])
def test_family_trainer_ema_and_preview_in_original_lexical_scope(decay):
    """Retain the entire actual trainer's symbol table, not a detached wrapper.

    The injected early return avoids dataset/model/GPU loading. The original
    body remains in the compiled function: even unreachable conditional
    imports bind locals, which is precisely the bug this regression catches.
    """
    import ast
    import symtable
    from pathlib import Path
    from types import SimpleNamespace
    from fizgig.families import train
    path=Path(train.__file__)
    source=path.read_text(encoding="utf8")
    tree=ast.parse(source)
    fn,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_train_family"]
    symbols=next(t for t in symtable.symtable(source,str(path),"exec").get_children()
                 if t.get_name()=="_train_family")
    for name in ("TransactionalEMA","restore_all"):
        assert symbols.lookup(name).is_global(), f"{name} must not be a conditional trainer local"
    original=fn.body
    index,=[i for i,n in enumerate(original) if isinstance(n,ast.Assign)
            and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id=="ema" and isinstance(n.value,ast.Constant) and n.value.value is None]
    ema_branch=original[index+1]
    assert isinstance(ema_branch,ast.If) and "ema_decay" in ast.unparse(ema_branch.test)
    preview,=[n for n in original if isinstance(n,ast.FunctionDef) and n.name=="_run_memory_preview"]
    before=ast.parse("""
highres = False
strict_epoch = False
group = _fixture.group
net = _fixture.net
desc = _fixture.desc
optimizer = None
device = "cpu"
previews_off = [False]
_previews = _fixture.render
""").body
    after=ast.parse("""
_run_memory_preview(1)
return ema, previews_off[0]
""").body
    fn.body=before+[original[index],ema_branch,preview]+after+original
    ast.fix_missing_locations(fn)
    calls=[]
    fixture=SimpleNamespace(group=SimpleNamespace(num_train_items=16),
                            net=torch.nn.Linear(2,2),desc=SimpleNamespace(preview_park_optimizer=False),
                            render=lambda epoch:calls.append(epoch))
    namespace=dict(vars(train),_fixture=fixture)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),namespace)
    ema,disabled=namespace["_train_family"]("krea2","unused","unused","unused","unused",
                                            ema_decay=decay,max_train_epochs=3)
    assert calls==[1] and not disabled
    if decay:
        assert isinstance(ema,TransactionalEMA)
        ema.assert_raw()
    else:
        assert ema is None
