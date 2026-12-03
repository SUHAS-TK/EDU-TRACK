"""Queue data structure (FIFO) for processing incoming attendance entries."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional


class AttendanceQueue:
    """FIFO Queue implemented using collections.deque for pending and processed attendance entries."""

    def __init__(self) -> None:
        self._pending: deque[Dict[str, Any]] = deque()
        self._processed: List[Dict[str, Any]] = []

    def enqueue(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Add an attendance entry to the rear of the pending queue."""
        if not isinstance(record, dict):
            raise TypeError("Queue record must be a dictionary.")

        entry = dict(record)
        entry.setdefault("queued_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        entry["status"] = "Pending"
        self._pending.append(entry)
        return entry

    def dequeue(self) -> Dict[str, Any]:
        """Remove and process the front attendance entry in FIFO order."""
        if self.is_empty():
            raise IndexError("Queue underflow: no pending attendance entries to process.")

        entry = self._pending.popleft()
        entry["status"] = "Processed"
        entry["processed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._processed.append(dict(entry))
        return entry

    def front(self) -> Optional[Dict[str, Any]]:
        """Inspect the front pending entry without removing it, or return None if empty."""
        if self.is_empty():
            return None
        return dict(self._pending[0])

    def display(self) -> List[Dict[str, Any]]:
        """Return all pending queue entries in FIFO order (front to rear)."""
        return [dict(item) for item in self._pending]

    def display_processed(self) -> List[Dict[str, Any]]:
        """Return all processed entries ordered from most recently processed to oldest."""
        return [dict(item) for item in reversed(self._processed)]

    def is_empty(self) -> bool:
        """Check whether the pending queue is empty."""
        return len(self._pending) == 0

    def size(self) -> int:
        """Return the number of pending entries in the queue."""
        return len(self._pending)

    def processed_count(self) -> int:
        """Return total number of processed entries."""
        return len(self._processed)

    def clear(self) -> None:
        """Reset both pending and processed entries."""
        self._pending.clear()
        self._processed.clear()
