"""Run the flat-board Detect (``POST /calibration/detect_views``) to its end, as the page does.

The route answers a request it refuses at once, and otherwise starts a job whose status route reports
``processed`` of ``total`` views and, once completed, carries the detection answer. :func:`detect_views` returns
what the page ends up reading: the refusal (its status code and body), or the finished job (200 and the job's
status body, ``status`` completed or failed).

Import as ``from fixtures.detect_views_job import detect_views``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

DETECT_VIEWS = "/calibration/detect_views"
STATUS = "/calibration/detect_views/status/{job_id}"
JOB_TIMEOUT_S = 300.0  # a set of rendered views on a busy machine, with spawn workers
POLL_S = 0.05
FINISHED = ("completed", "failed")


@dataclass
class Answer:
    """What the page reads in the end: the refusal, or the finished job's status body. ``polls`` holds every status
    body read while the job ran, in order."""

    status_code: int
    body: Dict[str, Any]
    polls: List[Dict[str, Any]] = field(default_factory=list)

    def get_json(self) -> Dict[str, Any]:
        return self.body


def detect_views(client, body: Dict[str, Any], prefix: str = "") -> Answer:
    """POST ``body`` to detect_views and, when it starts a job, poll the job to its end. ``prefix`` goes before
    each path, for a client that does not add the app's ``/backend`` itself."""
    r = client.post(prefix + DETECT_VIEWS, json=body)
    started = r.get_json()
    if r.status_code != 200 or "job_id" not in started:
        return Answer(r.status_code, started)
    return wait_for_job(client, started["job_id"], prefix)


def wait_for_job(client, job_id: str, prefix: str = "") -> Answer:
    """Poll the detect_views job ``job_id`` until it is completed or failed."""
    url = prefix + STATUS.format(job_id=job_id)
    polls: List[Dict[str, Any]] = []
    deadline = time.time() + JOB_TIMEOUT_S
    while time.time() < deadline:
        s = client.get(url)
        job = s.get_json()
        assert s.status_code == 200, job
        polls.append(job)
        if job.get("status") in FINISHED:
            return Answer(200, job, polls)
        time.sleep(POLL_S)
    raise AssertionError(
        f"detect_views job {job_id} did not finish within {JOB_TIMEOUT_S}s"
    )
