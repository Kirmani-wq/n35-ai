import logging
import re
from pathlib import Path

from app.schemas.knowledge import KnowledgeRecord
from app.schemas.knowledge_review import KnowledgeReview
from app.knowledge.review import review_is_complete

logger = logging.getLogger(__name__)

REVIEWS_PATH = Path(__file__).parent / "reviews"


class KnowledgeReviewRegistry:

    def __init__(self, directory=REVIEWS_PATH):
        self.directory = Path(directory)

    def is_approved(self, record: KnowledgeRecord) -> bool:

        if not re.fullmatch(
            r"[a-zA-Z0-9_-]+", record.knowledge_id
        ):
            return False

        path = self.directory / (
            f"{record.knowledge_id}_v{record.version}.json"
        )

        try:
            review = KnowledgeReview.model_validate_json(
                path.read_text()
            )

            return review_is_complete(record, review)

        except Exception:
            logger.debug("Knowledge review unavailable")
            return False
