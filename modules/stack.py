"""Stack data structure (LIFO) for tracking recent attendance modifications."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional


class AttendanceStack:
    """LIFO Stack implemented using collections.deque to track recent attendance updates."""

    def __init__(self, max_size: Optional[int] = 100) -> None:
        self._items: deque[Dict[str, Any]] = deque()
        self.max_size = max_size

    def push(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Push an attendance modification record onto the top of the stack."""
        if not isinstance(record, dict):
            raise TypeError("Stack record must be a dictionary.")

        entry = dict(record)
        entry.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        entry.setdefault("action", "Attendance Update")

        # Keep stack bounded if max_size is configured by dropping oldest bottom entry
        if self.max_size is not None and len(self._items) >= self.max_size:
            self._items.popleft()

        self._items.append(entry)
        return entry

    def pop(self) -> Dict[str, Any]:
        """Remove and return the most recent attendance record from the top of the stack."""
        if self.is_empty():
            raise IndexError("Stack underflow: no attendance updates available to pop.")
        return self._items.pop()

    def peek(self) -> Optional[Dict[str, Any]]:
        """Return the most recent attendance record without removing it, or None if empty."""
        if self.is_empty():
            return None
        return dict(self._items[-1])

    def display(self) -> List[Dict[str, Any]]:
        """Return all stack entries ordered from Top (latest) to Bottom (oldest)."""
        return [dict(item) for item in reversed(self._items)]

    def is_empty(self) -> bool:
        """Check whether the stack has no entries."""
        return len(self._items) == 0

    def size(self) -> int:
        """Return the number of records currently in the stack."""
        return len(self._items)

    def clear(self) -> None:
        """Remove all entries from the stack."""
        self._items.clear()
