"""
Unified training entrypoint.

Dispatches to algorithm-specific trainer modules while providing a single
stable CLI surface:

    python -m scripts.train --algo sac --lat ... --lon ... [trainer args...]
"""
from __future__ import annotations

import argparse
import importlib
import sys


ALGO_MODULES: dict[str, str] = {
    "sac": "scripts.train_sac",
    "ddpg": "scripts.train_ddpg",
    "rppo": "scripts.train_rppo",
    "tqc": "scripts.train_tqc",
    "ppo": "scripts.train_ppo",
    "a2c": "scripts.train_a2c",
}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Unified algorithm trainer dispatcher",
        add_help=False,
    )
    p.add_argument("--algo", choices=sorted(ALGO_MODULES), required=False)
    p.add_argument("-h", "--help", action="store_true")
    args, passthrough = p.parse_known_args()

    if args.help and args.algo is None:
        help_parser = argparse.ArgumentParser(description="Unified algorithm trainer dispatcher")
        help_parser.add_argument("--algo", choices=sorted(ALGO_MODULES), required=True)
        help_parser.print_help()
        return

    if args.algo is None:
        p.error("--algo is required")

    module_name = ALGO_MODULES[args.algo]
    module = importlib.import_module(module_name)
    if not hasattr(module, "main"):
        raise RuntimeError(f"Trainer module {module_name} has no main()")

    # Rebuild argv for the delegated trainer.
    if args.help and "--help" not in passthrough and "-h" not in passthrough:
        passthrough = [*passthrough, "--help"]
    sys.argv = [f"{module_name}.py", *passthrough]
    module.main()


if __name__ == "__main__":
    main()
