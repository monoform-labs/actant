"""Validate the external references that can settle unresolved provider work."""


def require_reference(value: str) -> None:
    """Keep a single printable reference, bounded in the database's UTF-8 encoding."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or not value.isprintable()
        or len(value.encode("utf-8")) > 512
    ):
        raise ValueError("expected a short, printable external evidence reference")
