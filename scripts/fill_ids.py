"""Thin wrapper: replace `id: GENERATE` placeholders in question files.

The logic lives in personal_llm_benchmark.fill_ids; the same code runs as
`personal-llm-benchmark fill-ids`. Usage:

    python scripts/fill_ids.py [PATH ...]

Each PATH is a YAML file or a directory whose *.yaml files are processed.
The default is personal/questions.
"""

import sys

from personal_llm_benchmark.fill_ids import main

if __name__ == "__main__":
    sys.exit(main())
