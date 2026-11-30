"""Module entry point: delegate to the canonically imported CLI module.

Kept as a thin shim on purpose — running ``python -m askdocs.evaluation``
executes this file as ``__main__``, a second module copy; all logic lives in
``askdocs.evaluation.cli`` so imports stay canonical (see the S05 worker
gotcha in AUTOMATION.md).
"""

from askdocs.evaluation.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
