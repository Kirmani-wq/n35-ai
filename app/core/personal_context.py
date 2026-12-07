from app.schemas.personal_context import PersonalContext
from app.schemas.companion import CompanionRequest


def get_validated_context(
    request: CompanionRequest,
    risk: str,
) -> PersonalContext:

    if risk not in ("none", "low"):
        return PersonalContext()

    try:
        return PersonalContext.model_validate({
            "items": request.user_context.get("items", []),
            "longitudinal_items": (
                request.user_context.get("longitudinal_items", [])
            ),
        })

    except Exception:
        return PersonalContext()
