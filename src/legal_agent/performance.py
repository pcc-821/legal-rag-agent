from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock
from time import perf_counter


_active = ContextVar('performance', default=None)


class Performance:
    def __init__(self):
        self.lock = Lock()
        self.stages = {}
        self.events = Counter()

    def snapshot(self):
        with self.lock:
            return {'stages': {key: {'calls': count, 'elapsed_ms': round(elapsed, 2)}
                               for key, (count, elapsed) in sorted(self.stages.items())},
                    'events': dict(self.events)}


@contextmanager
def collect():
    token = _active.set(Performance())
    try:
        yield
    finally:
        _active.reset(token)


def snapshot():
    performance = _active.get()
    return performance.snapshot() if performance else None


def count(event, amount=1):
    performance = _active.get()
    if performance:
        with performance.lock:
            performance.events[event] += amount


@contextmanager
def measure(stage):
    performance = _active.get()
    if not performance:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        with performance.lock:
            count_before, elapsed_before = performance.stages.get(stage, (0, 0))
            performance.stages[stage] = (count_before + 1, elapsed_before + 1000 * (perf_counter() - started))


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with measure(stage):
                return function(*args, **kwargs)
        return wrapped
    return decorate
