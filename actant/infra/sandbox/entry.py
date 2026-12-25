"""The service host's command line, and a container sandbox's entrypoint.

::

    python -m actant.infra.sandbox.entry '<HostConfig JSON>'

Apart from :mod:`actant.infra.sandbox.host`, which must be imported and never run as
``__main__``: a service that imports it then sees the configuration ``main`` set.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from pydantic import ValidationError

import actant.infra.sandbox.host as host
from actant.infra.sandbox.protocol import HostConfig


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("usage: python -m actant.infra.sandbox.entry '<HostConfig JSON>'", file=sys.stderr)
        return 2
    try:
        config = HostConfig.model_validate_json(args[0])
    except ValidationError as error:
        print(f"invalid host config: {error}", file=sys.stderr)
        return 2
    return host.main(config)


if __name__ == "__main__":
    sys.exit(main())
