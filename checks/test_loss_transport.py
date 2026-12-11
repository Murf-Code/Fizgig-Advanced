import json

from fizgig.training import step_log
from fizgig.web import loss_transport as lt


def apply(response, before, revision):
    assert response["loss_protocol"] == 1
    if response.get("unchanged"):
        assert response["revision"] == revision
        return before
    if "data" in response:
        return response["data"]
    assert response["base"] == revision
    data = dict(response["meta"])
    for name, (prefix, tail) in response["tails"].items():
        data[name] = before.get(name, [])[:prefix] + tail
    return data


def test_exact_incremental_loss_transport_through_stride_resume_and_metadata(tmp_path):
    path = tmp_path / ".fizgig_loss_test.jsonl"
    log = step_log.StepLog(str(tmp_path), "test")
    transport = lt.LossTransport()
    scope = ("folder", "test", "run", 1)
    revision, previous = "", None

    def check(expect=None):
        nonlocal revision, previous
        data = step_log.read(path, 80)
        data["best_checkpoint"] = {"step": 8, "score": .4}
        if expect == "metadata":
            data["best_checkpoint"] = None
        response = transport.response(scope, data, revision)
        reconstructed = apply(response, previous, revision)
        assert reconstructed == data
        assert lt._encode(reconstructed) == lt._encode(data)
        previous, revision = reconstructed, response["revision"]
        if expect == "unchanged":
            assert response["unchanged"] is True
            assert len(lt._encode(response)) < 160
        if expect in ("delta", "metadata"):
            assert response["base"]
            assert len(lt._encode(response)) < len(lt._encode({"loss_protocol":1,"revision":revision,"data":data}))
        return response

    for i in range(1, 76):
        log.add(i, (i-1)//20+1, i/100, .001 if i%20==0 else None)
    log.flush()
    check()
    check("unchanged")
    log.add(76, 4, .123)
    log.flush()
    check("delta")  # partial epoch mean changes, not append-only
    log.add_validation(76,4,.4,per_t=[.3,.5],groups=[.2,None,.6],seg=2)
    check("delta")
    log.add_polora(76,.5,.8)
    log.add_stop(76,4,60,3,.4)
    check("delta")
    check("metadata")  # marker changed without new loss rows
    for i in range(77, 105):
        log.add(i, (i-1)//20+1, i/100)
    log.flush()
    check()  # stride changes: full replacement or exact patch
    assert previous["stride"] == 2
    log = step_log.StepLog(str(tmp_path),"test",start_step=50)
    log.add(51,3,.25)
    log.flush()
    check()  # truncation/rewind
    assert previous["steps"] == 51


def test_cache_bounded_and_scope_isolated(monkeypatch):
    monkeypatch.setattr(lt, "MAX_SNAPSHOTS", 2)
    monkeypatch.setattr(lt, "MAX_BYTES", 4096)
    t = lt.LossTransport()
    data = {"points": [[i,1,.5,None] for i in range(60)],"epochs":[],"steps":60}
    first = t.response(("run",1),data)
    token = first["revision"]
    assert "data" in t.response(("run",2),data,token)
    for i in range(3,10):
        t.response(("run",i),data)
    assert len(t.snapshots) <= 2 and t.bytes <= 4096
    # Cache eviction does not prevent exact unchanged detection, but a changed
    # snapshot with an evicted base must be transmitted in full.
    assert t.response(("run",1),data,token)["unchanged"]
    assert "data" in t.response(("run",1),{**data,"steps":61},token)
    large = {"points": [[i,1,.5,None] for i in range(10000)]}
    assert "data" in t.response(("run",1),large,token)
    assert len(t.snapshots) <= 2 and t.bytes <= 4096
    assert t.bytes == sum(map(len,t.snapshots.values()))


def test_removed_series_and_metadata_roundtrip():
    t = lt.LossTransport()
    scope = ("x",)
    a = {"points": [[i,1,.2,None] for i in range(100)],"epochs":[],"polora":[[10,.5,.5]],"stop":{"step":10}}
    first = t.response(scope,a)
    b = {"points": a["points"][:-1], "epochs": [], "val":[]}
    second = t.response(scope,b,first["revision"])
    assert apply(second,a,first["revision"]) == b
    assert "stop" not in b and "polora" not in b
