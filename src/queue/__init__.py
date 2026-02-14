"""
Queue dispatch and worker processing (Steps 2 and 7).

Provides the sharded BullMQ-style queue abstraction for dispatching
OTel ingestion jobs and the worker processor for consuming them.
"""

from .dispatcher import QueueDispatcher
from .worker_processor import WorkerProcessor

__all__ = ["QueueDispatcher", "WorkerProcessor"]
