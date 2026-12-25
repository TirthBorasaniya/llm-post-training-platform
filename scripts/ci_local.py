"""Run CI jobs in a fresh clone on this machine, to reproduce failures of a clean install."""

import sys

from llmplatform.common.ci_local import main

if __name__ == "__main__":
    sys.exit(main())
