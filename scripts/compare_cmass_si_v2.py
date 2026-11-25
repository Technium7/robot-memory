"""Run compare_cmass_ema.py's protocol (shared m50, top-1, r/b cap 4, 100 online episodes per task) for the
scale-invariant v2 checkpoint only. Same code path; the only change is that the training-settings check ignores the
validation set size, which v2 enlarged on purpose. Results go to cmass_ema_compare/cmass_si_ema_v2/."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import compare_cmass_ema as c
c.ARMS = ({"name": "cmass_si_ema_v2", "label": "cMass scale-invariant EMA v2", "dirname": "compressor_cmass_si_ema_v2",
           "checkpoint": "general_last_h_cmass_si_ema_v2.pt", "scale_invariant": True},)
c.SETTING_KEYS = tuple(k for k in c.SETTING_KEYS if k not in ("validation_queries", "validation_references"))
c.write_report = lambda: False  # Jack's report expects his two arms; we compare separately
# Nidhi's branch predates the exponent_cap argument that Jack's script passes (it lives on general-task-benchmark).
# steering_exponent reads adaptive_steering.EXPONENT_CAP at call time, so setting it reproduces cap=4 exactly.
import robot_memory.adaptive_steering as _steer
_orig_run = c._run_condition
def _run_condition(**kw):
    cap = kw.pop("exponent_cap", None)
    if cap is not None:
        _steer.EXPONENT_CAP = float(cap)
    return _orig_run(**kw)
c._run_condition = _run_condition
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--stage", choices=("bank", "eval"), required=True)
    p.add_argument("--tasks", nargs="*", default=None); p.add_argument("--shard", default=None); a = p.parse_args()
    c.apply_default_env()
    if a.stage == "bank": c.build_banks("cpu")
    else: c.evaluate("cuda", list(a.tasks) if a.tasks else list(c.EVAL_TASKS))
