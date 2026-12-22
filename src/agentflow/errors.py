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