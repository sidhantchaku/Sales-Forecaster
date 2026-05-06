from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.training_service import registry_summary, train_all_models
from app.utils.logging import configure_logging


def main() -> None:
    configure_logging()
    train_all_models()
    print(json.dumps(registry_summary(), indent=2))


if __name__ == "__main__":
    main()
