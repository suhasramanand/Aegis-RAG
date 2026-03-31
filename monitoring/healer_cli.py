"""CLI entry: `python -m monitoring.healer_cli` (requires env / `.env`)."""

from __future__ import annotations

import asyncio

from core.settings import get_settings
from monitoring.healer import run_healer_forever


def main() -> None:
    asyncio.run(run_healer_forever(get_settings()))


if __name__ == "__main__":
    main()
