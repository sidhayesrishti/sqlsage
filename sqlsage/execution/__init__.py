"""Safe, read-only query execution."""

from sqlsage.execution.guard import check_read_only, is_read_only
from sqlsage.execution.safe_executor import SafeExecutor

__all__ = ["SafeExecutor", "check_read_only", "is_read_only"]
