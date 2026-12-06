from fizgig.training.update_cadence import ValidationCadence
import pytest


@pytest.mark.parametrize("length,accum,interval", [(20,4,5),(9,4,2),(3,4,2),(5,4,5),(1,4,1)])
def test_validation_on_first_completed_boundary(length, accum, interval):
    cadence = ValidationCadence(interval)
    checked = []
    for step in range(1,length+1):
        if (step % accum == 0 or step == length) and cadence.due(step):
            checked.append(step)
            cadence.served(step)
    boundaries = [s for s in range(1,length+1) if s % accum == 0 or s == length]
    expected = []
    for due in range(interval,length+1,interval):
        hit = next((s for s in boundaries if s >= due), None)
        if hit is not None and hit not in expected:
            expected.append(hit)
    assert checked == expected


def test_pending_validation_survives_resume_and_readiness():
    c = ValidationCadence(5)
    assert not c.due(8, False)
    c = ValidationCadence(5, 8, c.snapshot())
    assert c.due(8)
    c.served(8)
    assert not c.due(8)
    assert c.due(12)
    c.served(12)
    assert c.snapshot()["next_step"] == 15
    assert not ValidationCadence(0).due(100)


@pytest.mark.parametrize("steps,accum,epochs,updates,decay", [
    (32,1,10,320,.9875),(16,1,10,160,.975),(16,4,10,40,.9),
    (8,4,10,20,.8),(5,4,10,20,.8),(3,4,1,1,.5)])
def test_short_ema_update_schedule(steps, accum, epochs, updates, decay):
    from fizgig.training.update_cadence import short_ema_schedule
    actual, weight = short_ema_schedule(steps,accum,epochs)
    assert actual == updates
    assert weight == pytest.approx(decay)


def test_resume_keeps_resolved_short_ema_schedule():
    from fizgig.training.update_cadence import restored_short_ema
    assert restored_short_ema({"decay":.9,"ramp":2}) == (.9,2)
    assert restored_short_ema({"decay":.8}) == (.8,2)
    with pytest.raises(ValueError):
        restored_short_ema({"decay":float("nan")})
