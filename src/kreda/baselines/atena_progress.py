
import threading
import time


class TrainingProgress:
    def __init__(self, total, interval=30., emit=None):
        self.total = total
        self.interval = interval
        self.emit = emit or (lambda message: print(message, flush=True))
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.state = {"phase": "initialization", "interactions": 0, "updates": 0}
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True, name="atena-progress")

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def report(self):
        with self.lock:
            state = dict(self.state)
        elapsed = time.monotonic() - self.started
        self.emit(f"ATENA: heartbeat phase={state['phase']}, "
                  f"interactions={state['interactions']}/{self.total}, "
                  f"optimizer_updates={state['updates']}, elapsed_s={elapsed:.1f}")

    def _run(self):
        while not self.stop.wait(self.interval):
            self.report()

    def __enter__(self):
        self.report()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        self.thread.join()
        self.update(phase="failed" if exc_type else "completed")
        self.report()
