"""Serve CLI: load bundle, expose POST /decide (job features -> decision)."""
from __future__ import annotations

from hpc_io_scheduler.pipeline import main_serve


def main(argv: list[str] | None = None) -> None:
    main_serve(argv)


if __name__ == "__main__":
    main()
