"""Central ``max_tokens`` per LLM role (``PipelineConfig.token_limits``).

One table, so a role's limit is set in one place and read by its module.
Roles are the ``LLMRequest.role`` prefixes; counterfactual and replay calls
(``m5.adjudicator.counterfactual``) use their base role's limit.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

__all__ = ["DEFAULT_TOKEN_LIMITS", "merge_token_limits"]

DEFAULT_TOKEN_LIMITS: Mapping[str, int] = MappingProxyType(
    {
        # ~90 tokens/item x 4 items x 9 criteria (recheck reuses the same budget)
        "m1.evidence": 3200,
        "m1.recheck": 3200,
        "m2.draft": 400,
        "m4a.meaning": 500,
        "m4b.temporal": 300,
        "m5.adjudicator": 500,
    }
)


def merge_token_limits(override: Mapping[str, int] | None) -> dict[str, int]:
    """Defaults with ``override`` applied; unknown roles and non-positive
    limits are errors (a typo must not silently keep the default)."""

    merged = dict(DEFAULT_TOKEN_LIMITS)
    for role, limit in (override or {}).items():
        if role not in merged:
            raise ValueError(
                f"unknown token_limits role {role!r}; roles: {sorted(merged)}"
            )
        if int(limit) <= 0:
            raise ValueError(f"token_limits[{role!r}] must be positive")
        merged[role] = int(limit)
    return merged
