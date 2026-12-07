from collections import defaultdict
from datetime import datetime, timedelta

from app.schemas.response_learning import (
    InterventionFeedback,
    InterventionResponseProfile,
)

from app.interventions.library import get_intervention


class ResponseLearningEngine:

    def analyse(
        self,
        feedback: list[InterventionFeedback],
        reference_time: datetime,
    ) -> list[InterventionResponseProfile]:

        if reference_time.utcoffset() is None:
            raise ValueError(
                "Reference time must be timezone-aware."
            )

        grouped = defaultdict(list)
        seen = {}

        cutoff = reference_time - timedelta(days=90)

        for item in feedback:

            if item.feedback_id in seen:
                if seen[item.feedback_id] != item:
                    raise ValueError(
                        "Conflicting feedback records."
                    )
                continue

            seen[item.feedback_id] = item

            if get_intervention(item.intervention_id) is None:
                continue

            if item.recorded_at > reference_time:
                continue

            # Retain older negative safety preferences.
            if item.recorded_at < cutoff and (
                item.helpfulness != "increased_discomfort"
            ):
                continue

            grouped[item.intervention_id].append(item)

        profiles = []

        for intervention_id, records in sorted(
            grouped.items()
        ):

            counts = {
                "helpful": 0,
                "context_dependent": 0,
                "uncertain": 0,
                "unhelpful": 0,
                "increased_discomfort": 0,
            }

            for item in records:
                counts[item.helpfulness] += 1

            total = len(records)

            informative = total - counts["uncertain"]

            if informative < 3:
                evidence = "insufficient"
            elif informative < 6:
                evidence = "limited"
            elif informative < 10:
                evidence = "moderate"
            else:
                evidence = "strong"

            if counts["increased_discomfort"] > 0:
                recommendation = "avoid_recommending"

            elif (
                counts["unhelpful"] >= 2
                and counts["unhelpful"] >= counts["helpful"]
            ):
                recommendation = "avoid_recommending"

            elif informative < 3:
                recommendation = "insufficient_evidence"

            elif (
                counts["helpful"] >= 3
                and counts["helpful"] / informative >= 0.75
                and counts["unhelpful"] == 0
            ):
                recommendation = "consider_when_appropriate"

            else:
                recommendation = "context_sensitive"

            profiles.append(
                InterventionResponseProfile(
                    intervention_id=intervention_id,
                    total_feedback=total,
                    helpful_count=counts["helpful"],
                    context_dependent_count=(
                        counts["context_dependent"]
                    ),
                    uncertain_count=counts["uncertain"],
                    unhelpful_count=counts["unhelpful"],
                    discomfort_count=(
                        counts["increased_discomfort"]
                    ),
                    evidence_level=evidence,
                    recommendation=recommendation,
                    supporting_feedback_ids=sorted(
                        item.feedback_id
                        for item in records
                    ),
                    requires_confirmation=True,
                )
            )

        return profiles


    def analyse_context(
        self,
        feedback: list[InterventionFeedback],
        reference_time: datetime,
        context: str,
    ) -> list[InterventionResponseProfile]:

        if context not in (
            "overwhelm",
            "anxiety",
            "rumination",
            "reassurance_seeking",
            "self_criticism",
            "low_energy",
            "other",
        ):
            return []

        # Validate the complete feedback history.
        self.analyse(feedback, reference_time)

        relevant_feedback = [
            item for item in feedback
            if (
                item.context == context
                or item.helpfulness == "increased_discomfort"
            )
        ]

        return self.analyse(
            relevant_feedback,
            reference_time,
        )
