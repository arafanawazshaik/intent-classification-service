"""
Gunicorn Configuration for Production Deployment
Tuned for ML inference workload on GCP Compute Engine (4 vCPU, 16GB RAM).
"""

import multiprocessing
import os

# Server Socket
bind = os.environ.get("GUNICORN_BIND", "0.0.0.0:5000")
backlog = 2048

# Worker Processes
# For ML inference: fewer workers than typical web apps because each worker
# holds a copy of the model in memory. Rule: (CPU cores) + 1 for CPU-bound work.
workers = int(os.environ.get("GUNICORN_WORKERS", multiprocessing.cpu_count() + 1))
worker_class = "sync"  # sync workers for Flask (no async support in Flask 1.x)
worker_connections = 1000
timeout = 120  # Higher timeout for model inference
keepalive = 5
max_requests = 1000  # Restart workers after N requests to prevent memory leaks
max_requests_jitter = 50  # Add randomness to prevent all workers restarting at once

# Logging
accesslog = "-"  # stdout
errorlog = "-"   # stderr
loglevel = os.environ.get("GUNICORN_LOG_LEVEL", "info")
access_log_format = (
    '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s "%(f)s" "%(a)s" %(D)s'
)

# Process Naming
proc_name = "intent-classification-service"


# Server Hooks
def on_starting(server):
    """Called just before the master process is initialized."""
    server.log.info("Intent Classification Service starting...")


def post_fork(server, worker):
    """Called just after a worker has been forked."""
    server.log.info(f"Worker spawned (pid: {worker.pid})")


def pre_exec(server):
    """Called just before a new master process is forked."""
    server.log.info("Forked child, re-executing.")


def when_ready(server):
    """Called just after the server is started."""
    server.log.info("Server is ready. Spawning workers.")


def worker_int(worker):
    """Called when a worker receives the INT or QUIT signal."""
    worker.log.info("Worker received INT or QUIT signal")


def worker_abort(worker):
    """Called when a worker receives the SIGABRT signal (timeout)."""
    worker.log.warning(f"Worker {worker.pid} was aborted (timeout).")