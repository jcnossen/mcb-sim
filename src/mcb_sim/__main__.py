"""Allow running `python -m mcb_sim`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
