class ModelError(Exception):
    """Base class for every failure from the model layer."""


class AuthenticationError(ModelError):
    """The API key is missing, wrong, or not permitted."""


class RateLimitError(ModelError):
    """The provider rejected the call because of quota or rate limits."""


class InvalidRequestError(ModelError):
    """The request itself was malformed or too large."""


class ProviderError(ModelError):
    """Any other provider-side failure."""


class ToolError(Exception):
    """A tool failed in a way the model can recover from. Returned to the model as a result."""


class MaxStepsExceeded(Exception):
    """The agent loop hit its step limit without a final answer."""

    def __init__(self, max_steps: int) -> None:
        super().__init__(f"agent did not finish within {max_steps} steps")
        self.max_steps = max_steps
