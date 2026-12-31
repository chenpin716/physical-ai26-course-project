"""FoodCourt V2: Four-color bowls & cups + cutlery (knife/fork/spoon) + recyclable/non-recyclable trash.

Completely independent from V1 (`color16/`) and protected simulator benchmarks.
"""
from foodcourt_v2.ontology import (
    ALL_V2_COMMANDS,
    CATEGORY_TO_BIN,
    SUBTYPE_TO_CATEGORY,
    V1_COMMANDS,
    V2_EXTRA_COMMANDS,
    destination_command,
    is_hazard,
    pick_command,
)

__all__ = [
    "ALL_V2_COMMANDS",
    "CATEGORY_TO_BIN",
    "SUBTYPE_TO_CATEGORY",
    "V1_COMMANDS",
    "V2_EXTRA_COMMANDS",
    "destination_command",
    "is_hazard",
    "pick_command",
]
