"""Opt-in, expensive evidence for the existing Selective resume gate.

No new trainer behavior or serialized state. Hash actual inputs, gradients,
raw factors, optimizer/EMA, private RNG and selector at the optimizer boundary.
Use for matched correctness runs, never for performance measurements.
"""
from fizgig.web.optimizer_match import input_hash, selective_audit

MARKER = "[selective-resume-trace] "
VERSION = 1

def before(driver, optimizer, params, case, realized_input, update):
    if not realized_input:
        raise RuntimeError("Selective resume trace missing realized input fingerprint")
    state = driver.selective_state_dict(include_anchors=False)
    if state["optimizer_steps"] + 1 != update:
        raise RuntimeError("Selective resume trace update/selector phase differs")
    active = driver.selective_active_blocks()
    record = {"version":VERSION,"update":update,"input":realized_input,
              "backend":type(optimizer).__module__+"."+type(optimizer).__name__,
              "active":active,"probe":bool(driver.selective_probe_due),
              "pre_gradients":input_hash([p.grad for p in params]),
              "group_lr_decay":[[float(g["lr"]),float(g["weight_decay"])] for g in optimizer.param_groups]}
    return record, selective_audit(optimizer,driver,case,active)

def after(record, inactive, driver, optimizer, params, case, ema, scheduler, generator):
    if inactive != selective_audit(optimizer,driver,case,record["active"]):
        raise RuntimeError("Selective resume trace: inactive raw weights or state changed")
    state = driver.selective_state_dict(include_anchors=False)
    if state["optimizer_steps"] != record["update"]:
        raise RuntimeError("Selective resume trace optimizer update was not acknowledged")
    record = dict(record)
    record.update(inactive_unchanged=True, raw=input_hash(list(params)),
                  optimizer=input_hash(optimizer.state_dict()), ema=input_hash(ema.state_dict()),
                  private_rng=input_hash(generator.get_state()), selector=input_hash(state),
                  next_active=state["active_blocks"], scores=state["scores"],
                  scheduler=None if scheduler is None else input_hash(scheduler.state_dict()))
    # Anchors are expensive but change only at a full probe. Endpoint state
    # comparator checks them at the save boundary as well.
    if record["probe"]:
        record["anchors"] = input_hash(driver._selective_anchor)
    return record
