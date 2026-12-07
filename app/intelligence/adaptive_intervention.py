from typing import Literal

from app.schemas.response_learning import (
    InterventionResponseProfile,
)


class AdaptiveInterventionPolicy:

    def assess(
        self,
        intervention_id: str,
        profiles: list[InterventionResponseProfile],
    ) -> Literal["neutral", "preferred", "caution", "avoid"]:

        matching = [
            profile
            for profile in profiles
            if profile.intervention_id == intervention_id
        ]

        if not matching:
            return "neutral"

        if any(
            profile.discomfort_count > 0
            or profile.recommendation == "avoid_recommending"
            for profile in matching
        ):
            return "avoid"

        if any(
            profile.recommendation == "context_sensitive"
            for profile in matching
        ):
            return "caution"

        if any(
            profile.recommendation == "consider_when_appropriate"
            and profile.helpful_count >= 3
            and profile.unhelpful_count == 0
            and profile.evidence_level != "insufficient"
            for profile in matching
        ):
            return "preferred"

        return "neutral"
