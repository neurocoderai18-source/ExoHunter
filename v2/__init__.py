"""Independent follow-up to the frozen V1 experiment."""

import json
from pathlib import Path

CONFIG = json.loads(Path(__file__).with_name("protocol.json").read_text())
