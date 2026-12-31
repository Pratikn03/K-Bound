"""Work for the processor beside the GPU: the five estimators without AETTA, and the MORPHEUS-style features.

It runs in helper programs that need numpy and scipy only. The estimates use the stored 16-bit logits.
"""
import math
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import kb100_common as K
import morpheus_features
import pub_scores as P

SOURCE_KEYS = ["acc", "n", "ac", "t_mc", "t_ne", "T", "ac_ts", "t_mc_ts", "t_ne_ts"]
_fixed, _set = {}, {"path": None}


def start(weight, class_mean):
    """Once in every helper program."""
    _fixed.update(weight=weight, class_mean=class_mean)
    parent = os.getppid()

    def end_with_parent():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(1)

    threading.Thread(target=end_with_parent, daemon=True).start()


def helpers(n, weight, class_mean):
    return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), initializer=start,
                               initargs=(weight, class_mean))


def frozen_outputs(path):
    if _set["path"] != path:
        with np.load(path, allow_pickle=False) as z:
            _set.update(path=path, logits=z["logits"], embedding=z["embedding"])
    return _set["logits"], _set["embedding"]


def probabilities16(logits16):
    from scipy.special import softmax
    with np.errstate(invalid="ignore"):
        return softmax(np.asarray(logits16, np.float64), axis=1)


def estimates(logits16, reference):
    """All estimates of pub_scores.py except AETTA. Class shares are uniform: one per class."""
    ref = {k: (math.nan if reference[k] is None else reference[k]) for k in SOURCE_KEYS}
    ref["class_counts"] = [1] * logits16.shape[1]
    return P.estimates(probabilities16(logits16), ref)


def features_of(path, numbers):
    logits, embedding = frozen_outputs(path)
    i = np.asarray(numbers, np.int64)
    return morpheus_features.features(logits[i], embedding[i], _fixed["weight"], _fixed["class_mean"])


def condition_rows(task):
    """Estimates of the frozen and of three adapted models, and the features on stream and pool."""
    logits, _ = frozen_outputs(task["frozen"])
    models = [("frozen", logits[np.asarray(task["pool"], np.int64)])] + list(zip(K.ADAPTERS, task["logits"]))
    est = []
    for (method, z), ref in zip(models, task["references"]):
        e = estimates(z, ref)
        e["aetta"] = task["aetta"][method][0]
        est.append({"condition": task["condition"], "method": method, **{k: e[k] for k in P.KEYS},
                    "aetta_random_seed": task["aetta"][method][1]})
    mor = [{"condition": task["condition"], "set": s, **features_of(task["frozen"], task[s])}
           for s in ("stream", "pool")]
    return est, mor


def long_stream_features(task):
    return features_of(task["frozen"], task["stream"])
