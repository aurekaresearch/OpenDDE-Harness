"""Domain errors preserved across the local RPC boundary."""

from __future__ import annotations


class StaleObservations(ValueError):
    code: str = "STALE_OBSERVATIONS"


class InvalidInputError(ValueError):
    """The data a caller passed to an operator (or a core tool) does not meet its precondition.

    The same input fails the same way on every run, so a host treats it as a terminal outcome: fix the data or the
    call, do not retry. It is the counterpart of ``LLMOutputError``, where the model's reply was
    unusable and the host decides on a retry by type.

    A ``ValueError`` subclass, so existing ``except ValueError`` handlers keep working. The message reads
    ``<whose field> <what is wrong>: <what the caller should do>`` and names what locates the offender (a message
    id, an owner id, an index), never the content of the user's data.
    """


class RequestBudgetExceeded(ValueError):
    """Base class for request budget-related errors.

    Raised when a model request would exceed size limits. Includes context
    about the stage, actual size, and limit for better diagnostics.
    """

    def __init__(self, stage: str, actual: int, limit: int, **kwargs):
        if type(actual) is not int or actual < 0 or type(limit) is not int or limit <= 0:
            raise ValueError("Budget error requires nonnegative bytes and a positive limit")
        self.stage = stage
        self.actual = actual
        self.limit = limit
        self.extra = kwargs
        over = actual - limit
        super().__init__(
            f"{stage} request exceeds budget: {actual} bytes > {limit} limit (over by {over} bytes, {over / limit:.1%})"
        )
