"""Fetch the Python source of the pinned serving packages, which the launch tests read."""

import sys

from llmplatform.serve.engine_sources import main

if __name__ == "__main__":
    sys.exit(main())
