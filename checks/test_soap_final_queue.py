from fizgig.web.geometry_benchmark import soap_settings, SOAP_NAMES
from fizgig.training.optimizers import parse_optimizer_args
from fizgig.web.geometry_report import parse_log


def test_soap_final_queue(tmp_path):
    a,b = soap_settings("test", str(tmp_path))
    assert {a["__geometry_compare"],b["__geometry_compare"]} == SOAP_NAMES
    assert {k:v for k,v in a.items() if k not in ("__geometry_compare","OPTIMIZER_ARGS","LORA_NAME","LORA_OUTPUT_DIR")} == {k:v for k,v in b.items() if k not in ("__geometry_compare","OPTIMIZER_ARGS","LORA_NAME","LORA_OUTPUT_DIR")}
    for row in (a,b):
        assert row["MAX_TRAIN_EPOCHS"] == "5"
        assert row["NETWORK_DIM"] == row["NETWORK_ALPHA"] == "32"
        assert row["DATASET_MEGAPIXELS"] == "0.25"
        assert row["FAMILY_EMA"] == "0.98 (recommended)"
        assert row["SAMPLE_ENABLED"] and row["SAMPLE_AT_FIRST"]
        assert parse_optimizer_args(row["OPTIMIZER_ARGS"])["max_precond_dim"] == 512
    assert parse_optimizer_args(b["OPTIMIZER_ARGS"])["variance_transport"] == "momentum"


def test_soap_parse():
    r = parse_log('[soap-final-input] {"steps_per_epoch":29}\n[soap-final-identity] {"case":"soap512-final"}\n[soap-final-epoch] {"epoch":1,"updates":29}')
    assert r["soap_input"] == [{"steps_per_epoch":29}]
    assert r["soap_identity"] == [{"case":"soap512-final"}]
    assert r["soap_epoch"] == [{"epoch":1,"updates":29}]
