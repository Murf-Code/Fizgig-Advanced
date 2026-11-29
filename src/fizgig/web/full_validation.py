"""Torch-free queue and evidence contract for the full validation research run."""
CASES = ("cuda-boundary-check", "vae-residency-check")
CHECKS = {
    CASES[0]: ("ema_partial_install", "ema_nested", "ema_restore_failure",
               "ring_body_recovery", "ring_uncertain_copy", "cleanup_failure_no_update"),
    CASES[1]: ("same_latent_float", "same_latent_pixels", "cpu_residency", "cache_clear"),
}


def verify(case, evidence):
    if not isinstance(evidence, dict) or evidence.get("version") != 1 or evidence.get("case") != case:
        return "Missing or incompatible full-validation evidence."
    checks = evidence.get("checks")
    if not isinstance(checks, dict) or set(checks) != set(CHECKS[case]) or any(v is not True for v in checks.values()):
        return "Required correctness checks did not all pass."
    if evidence.get("device") != "cuda" or not evidence.get("gpu"):
        return "CUDA evidence required."
    if case == CASES[1]:
        mem = evidence.get("memory", {})
        if any(type(mem.get(k)) is not int or mem[k] < 0 for k in
               ("resident_bytes", "parked_bytes", "resident_decode_peak", "parked_decode_peak")):
            return "Missing VAE memory evidence."
        if mem["resident_bytes"] <= mem["parked_bytes"]:
            return "VAE parking did not release live CUDA allocations."
    return None


def prerequisite(runs, case):
    required = CASES[:1] if case == CASES[1] else CASES if case not in CASES else ()
    for key in required:
        run = runs.get(key, {})
        if run.get("status") != "finished":
            return "Correctness prerequisite blocked: " + key + " (" + run.get("status", "missing") + ")"
        problem = verify(key, run.get("full_validation"))
        if problem:
            return key + ": " + problem
    return None
