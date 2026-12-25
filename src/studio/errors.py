class StudioError(Exception):
    """A problem the user can act on. The message is shown as is."""


class Cancelled(Exception):
    """Raised inside a job when the user stops it."""
