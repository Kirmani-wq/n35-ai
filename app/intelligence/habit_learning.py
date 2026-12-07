from collections import defaultdict
from datetime import datetime, timedelta

from app.habits.library import HABIT_LIBRARY

from app.schemas.habit_learning import (
    HabitFeedback,
    HabitResponseProfile,
)


class HabitResponseLearningEngine:

    def analyse(
        self,
        feedback: list[HabitFeedback],
        reference_time: datetime,
        current_capacity: str = "unknown",
    ) -> list[HabitResponseProfile]:

        if reference_time.utcoffset() is None:
            raise ValueError("Timezone-aware reference required.")

        valid_ids = {
            habit["id"] for habit in HABIT_LIBRARY
        }

        cutoff = reference_time - timedelta(days=90)

        grouped = defaultdict(list)
        seen = {}

        for item in feedback:

            if item.feedback_id in seen:
                if seen[item.feedback_id] != item:
                    raise ValueError("Conflicting habit feedback.")

                continue

            seen[item.feedback_id] = item

            if item.habit_id not in valid_ids:
                continue

            if item.recorded_at > reference_time:
                continue

            discomfort = (
                item.experience == "increased_discomfort"
            )

            if item.recorded_at < cutoff and not discomfort:
                continue

            if not discomfort and (
                current_capacity == "unknown"
                or item.capacity != current_capacity
            ):
                continue

            grouped[item.habit_id].append(item)

        profiles = []

        for habit_id, records in sorted(grouped.items()):

            counts = {
                "helpful": 0,
                "manageable": 0,
                "too_demanding": 0,
                "unhelpful": 0,
                "increased_discomfort": 0,
                "uncertain": 0,
            }

            for item in records:
                counts[item.experience] += 1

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

            helpful = counts["helpful"]
            manageable = counts["manageable"]
            demanding = counts["too_demanding"]
            unhelpful = counts["unhelpful"]
            discomfort = counts["increased_discomfort"]

            if discomfort > 0:
                preference = "avoid"

            elif unhelpful >= 2 and unhelpful >= helpful:
                preference = "avoid"

            elif demanding > 0 or unhelpful > 0:
                preference = "context_sensitive"

            elif informative < 3:
                preference = "neutral"

            elif (
                helpful >= 3
                and helpful / informative >= 0.75
            ):
                preference = "preferred"

            else:
                preference = "neutral"

            profiles.append(
                HabitResponseProfile(
                    habit_id=habit_id,
                    total_feedback=total,
                    helpful_count=helpful,
                    manageable_count=manageable,
                    demanding_count=demanding,
                    unhelpful_count=unhelpful,
                    discomfort_count=discomfort,
                    evidence_level=evidence,
                    preference=preference,
                    supporting_feedback_ids=sorted(
                        item.feedback_id
                        for item in records
                    ),
                )
            )

        return profiles
