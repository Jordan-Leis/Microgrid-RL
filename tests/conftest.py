from __future__ import annotations

import sys
from pathlib import Path


# Ensure repository root packages (envs/, scripts/, data_sources/) are importable
# no matter where pytest is invoked from.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
