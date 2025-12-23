#!/usr/bin/env python3
"""Script to run the Celery worker."""

import subprocess
import sys

if __name__ == "__main__":
    # Run Celery worker
    subprocess.run([
        sys.executable, "-m", "celery",
        "-A", "src.workers.celery_app",
        "worker",
        "--loglevel=info",
        "--concurrency=2",
    ])

