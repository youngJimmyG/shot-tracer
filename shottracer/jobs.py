"""One-at-a-time background jobs (exports)."""
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor


class Jobs:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self._state: dict[str, dict] = {}

    def submit(self, fn) -> str:
        """fn(progress) runs in the background; progress(fraction) updates the job."""
        jid = uuid.uuid4().hex[:12]
        with self._lock:
            self._state[jid] = {"state": "running", "progress": 0.0}

        def progress(f):
            with self._lock:
                self._state[jid]["progress"] = round(float(f), 3)

        def run():
            try:
                fn(progress)
                with self._lock:
                    self._state[jid].update(state="done", progress=1.0)
            except Exception as e:  # reported to the page
                with self._lock:
                    self._state[jid].update(state="error", error=str(e)[-500:])

        self._pool.submit(run)
        return jid

    def get(self, jid: str) -> dict | None:
        with self._lock:
            s = self._state.get(jid)
            return dict(s) if s else None
