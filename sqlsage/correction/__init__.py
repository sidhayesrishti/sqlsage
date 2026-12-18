"""Self-correction loop: retry failed queries with error feedback and schema widening."""

from sqlsage.correction.loop import CorrectionLoop, LoopOutcome

__all__ = ["CorrectionLoop", "LoopOutcome"]
