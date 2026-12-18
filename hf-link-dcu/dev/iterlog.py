"""Per-iteration accounting for the SCF logs: time, call count and peak memory of every phase.

``IterRecorder.wrap(obj, name, tag)`` replaces ``obj.name`` by a timed version; ``take()`` returns
and resets what was collected since the last call, so every ITER log line carries

    phases = {tag: {"s": seconds, "calls": n, "rss_peak_gib": ..., "gpu_peak_gib": ...}, ...}

A sampling thread (every 0.05 s, plus one sample at the entry and exit of every wrapped call) records the host RSS and, when ``gpu`` is set, the device-wide used
GPU memory, attributed to the phase running at that moment.  Phases are not nested: a wrapped call
made inside another wrapped call is attributed to the inner phase (its time is subtracted from the
outer one), so the phase times add up to the wrapped part of the iteration and
``other_s = iter_s - sum(phase s)`` is the unwrapped rest.
"""

from __future__ import annotations

import threading
import time


def _rss_gib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024 ** 2
    return float("nan")


class IterRecorder:
    def __init__(self, gpu=False, interval=0.05):
        self.gpu = bool(gpu)
        self._lock = threading.Lock()
        self._stack = []                 # running phases (innermost last)
        self._reset()
        self._run = True
        if self.gpu:
            import cupy
            self._cp = cupy
            self._dev = cupy.cuda.Device().id
        threading.Thread(target=self._sample, args=(interval,), daemon=True).start()

    def _reset(self):
        self.t, self.n, self.rss, self.gpum = {}, {}, {}, {}

    def _gpu_used(self):
        f, t = self._cp.cuda.runtime.memGetInfo()
        return (t - f) / 1024 ** 3

    def _note_mem(self, tag):
        r = _rss_gib()
        g = self._gpu_used() if self.gpu else None
        with self._lock:
            self.rss[tag] = max(self.rss.get(tag, 0.0), r)
            if g is not None:
                self.gpum[tag] = max(self.gpum.get(tag, 0.0), g)

    def _sample(self, interval):
        ctx = self._cp.cuda.Device(self._dev) if self.gpu else None
        if ctx is not None:
            ctx.__enter__()
        while self._run:
            tag = self._stack[-1] if self._stack else "other"
            r = _rss_gib()
            g = self._gpu_used() if self.gpu else None
            with self._lock:
                self.rss[tag] = max(self.rss.get(tag, 0.0), r)
                if g is not None:
                    self.gpum[tag] = max(self.gpum.get(tag, 0.0), g)
            time.sleep(interval)

    def wrap(self, obj, name, tag):
        f = getattr(obj, name)
        rec = self

        def timed(*a, **k):
            rec._stack.append(tag)
            rec._note_mem(tag)                      # entry: short phases fall between samples
            t0 = time.perf_counter()
            child0 = rec._child_time
            try:
                return f(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                rec._note_mem(tag)                  # exit
                rec._stack.pop()
                own = dt - (rec._child_time - child0)       # minus wrapped calls inside
                with rec._lock:
                    rec.t[tag] = rec.t.get(tag, 0.0) + own
                    rec.n[tag] = rec.n.get(tag, 0) + 1
                rec._child_time += own
        timed.__wrapped__ = f
        setattr(obj, name, timed)
        return f

    _child_time = 0.0

    def take(self):
        with self._lock:
            tags = set(self.t) | set(self.rss)
            out = {}
            for tag in sorted(tags):
                d = {"s": round(self.t.get(tag, 0.0), 3), "calls": self.n.get(tag, 0),
                     "rss_peak_gib": round(self.rss.get(tag, float("nan")), 2)}
                if self.gpu:
                    d["gpu_peak_gib"] = round(self.gpum.get(tag, float("nan")), 2)
                out[tag] = d
            self._reset()
        return out

    def stop(self):
        self._run = False


def other_seconds(iter_s, phases):
    """iter_s minus the time of the wrapped phases (the 'other' sampling bucket has no time)."""
    return round(iter_s - sum(v["s"] for k, v in phases.items() if k != "other"), 3)
