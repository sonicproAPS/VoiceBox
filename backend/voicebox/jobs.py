"""Background transcription jobs.

Long recordings take minutes to transcribe. Running them as jobs lets the
browser poll for progress and pick the result up again after a page reload,
instead of holding one HTTP request open for the whole time.
"""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# Finished jobs are kept in memory for this long so a reloaded page can still
# fetch the result.
KEEP_SECONDS = 24 * 3600


@dataclass
class Job:
    id: str
    filename: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    result: Optional[dict] = None
    error: Optional[str] = None
    created: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "status": self.status,
            "progress": round(self.progress, 4),
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    def __init__(self):
        # One job at a time: transcriptions already use all the CPU they can,
        # and two models in RAM at once is what we are trying to avoid.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        filename: str,
        work: Callable[[Callable[[float], None]], dict],
        on_error: Callable[[Exception], str],
        cleanup: Callable[[], None] = lambda: None,
    ) -> Job:
        job = Job(id=uuid.uuid4().hex, filename=filename)
        with self._lock:
            self._prune()
            self._jobs[job.id] = job

        def report(fraction: float) -> None:
            job.progress = max(job.progress, fraction)

        def run() -> None:
            job.status = "running"
            try:
                job.result = work(report)
                job.progress = 1.0
                job.status = "done"
            except Exception as e:
                job.error = on_error(e)
                job.status = "error"
            finally:
                cleanup()

        self._executor.submit(run)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def _prune(self) -> None:
        cutoff = time.time() - KEEP_SECONDS
        for job_id in [j.id for j in self._jobs.values() if j.created < cutoff and j.status in ("done", "error")]:
            del self._jobs[job_id]
