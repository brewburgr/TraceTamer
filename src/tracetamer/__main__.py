"""Allow the interface to be started with ``python -m tracetamer``."""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
