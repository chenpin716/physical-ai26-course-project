"""Adv45 live control for a single privileged collection rehearsal."""

import os

STAGE = "adv45-table"
PROFILE = "live16-collection-rehearsal"


def require_rehearsal():
    if (
        os.environ.get("EXPCTL_STAGE") != STAGE
        or os.environ.get("ADV45_PROFILE") != PROFILE
    ):
        raise SystemExit("requires dedicated expctl rehearsal")
