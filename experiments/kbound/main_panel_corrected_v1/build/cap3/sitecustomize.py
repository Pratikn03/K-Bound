# Limits every ProcessPoolExecutor to three workers. The analysis scripts ask for 3 to 6.
# Worker count does not enter any computation. Use: PYTHONPATH=<this folder>
import concurrent.futures as _c, concurrent.futures.process as _p
_i = _p.ProcessPoolExecutor.__init__
def _init(self, max_workers=None, *a, **k): _i(self, min(max_workers or 3, 3), *a, **k)
_p.ProcessPoolExecutor.__init__ = _init
