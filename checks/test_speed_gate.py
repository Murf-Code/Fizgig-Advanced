import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
from speed_gate import select
from speed_suite import qualified,LIMIT,MIN_FREE

def test_fail_closed_screen():
    def row(ms,passed=True):
        return {"stock":{"status":"finished","median_ms":10},
                "formats":{"q4":{"wide":{"status":"finished","median_ms":ms,"numerical_pass":passed}}}}
    assert select([row(10),row(10)],{"q4":["wide"]})["q4"]["mode"]=="wide"
    assert select([row(10),row(10,False)],{"q4":["wide"]})=={}
    assert select([row(12),row(12)],{"q4":["wide"]})=={}
    assert select([row(10),{"stock":{"status":"failed"}}],{"q4":["wide"]})=={}
    assert select([],{"q4":["wide"]})=={}

def test_full_gate():
    r={"status":"finished","completed_updates":LIMIT,"minimum_step_end_free_bytes":MIN_FREE,"median_step_seconds":8}
    assert qualified(r,7.38)
    assert not qualified({**r,"median_step_seconds":9},7.38)
    assert not qualified({**r,"minimum_step_end_free_bytes":MIN_FREE-1},7.38)
    assert not qualified({**r,"completed_updates":LIMIT-1},7.38)
