"""The Dask scheduler drops a silent worker after 5 minutes, on both cluster types.

The scheduler reads ``distributed.scheduler.worker-ttl`` from ``dask.config`` when
it is built, in the process that builds it; ``LocalCluster(config=...)`` reaches
the worker processes only. A long C call holds no lock the heartbeat needs (ctypes
releases the GIL), so 5 minutes is ample, and a dead worker is found in minutes
rather than half an hour.
"""

import copy
from types import SimpleNamespace

import dask
import pytest

import pivtools_cli.piv_cluster.cluster as cluster_module
from pivtools_cli.piv_cluster.cluster import WORKER_TTL, make_cluster

WORKER_TTL_S = 300.0
# A TTL distributed would never pick by itself, to see that make_cluster's reaches
# the scheduler.
PROBE_TTL = "7m"
PROBE_TTL_S = 420.0


def test_the_worker_ttl_is_five_minutes():
    assert dask.utils.parse_timedelta(WORKER_TTL) == WORKER_TTL_S


def test_the_local_scheduler_runs_with_the_worker_ttl(monkeypatch):
    """A value other than distributed's own 5-minute default proves it is ours."""
    monkeypatch.setattr(cluster_module, "WORKER_TTL", PROBE_TTL)
    config = SimpleNamespace(
        cluster_type="local",
        dask_workers_per_node=1,
        dask_memory_limit="1GB",
        dask_nanny=False,
    )
    cluster, client = make_cluster(config)
    try:
        ttl = client.run_on_scheduler(lambda dask_scheduler: dask_scheduler.worker_ttl)
    finally:
        client.close()
        cluster.close()
    assert ttl == PROBE_TTL_S


def test_the_slurm_scheduler_is_built_with_the_worker_ttl(monkeypatch):
    """The Slurm scheduler also runs in this process, built by SLURMCluster."""
    seen = {}

    class FakeSLURMCluster:
        def __init__(self, **kwargs):
            seen["ttl"] = dask.config.get("distributed.scheduler.worker-ttl")

        def scale(self, jobs):
            raise _Built

    class _Built(Exception):
        pass

    # The Slurm branch sets dask.config globally; keep that inside this test.
    monkeypatch.setattr(dask.config, "config", copy.deepcopy(dask.config.config))
    monkeypatch.setattr(cluster_module, "SLURMCluster", FakeSLURMCluster)
    config = SimpleNamespace(
        cluster_type="slurm",
        n_nodes=1,
        dask_workers_per_node=1,
        slurm_partition="p",
        slurm_walltime="00:10:00",
        slurm_memory_limit="1GB",
        slurm_interface="lo",
        slurm_job_extra=[],
        slurm_job_prologue=[],
    )
    with pytest.raises(_Built):
        make_cluster(config)
    assert seen["ttl"] == WORKER_TTL
