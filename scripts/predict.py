from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.training_service import predict_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate next 8-week forecast for a state.")
    parser.add_argument("state", help="State name, for example Alabama")
    args = parser.parse_args()
    print(json.dumps(predict_state(args.state), indent=2))


if __name__ == "__main__":
    main()
