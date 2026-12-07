
import os
import secrets

from dotenv import load_dotenv
from fastapi import Header, HTTPException


load_dotenv()


def require_internal_auth(
    x_internal_api_secret: str | None = Header(default=None),
) -> None:

    expected_secret = os.getenv("N35_INTERNAL_API_SECRET")

    # Fail closed if the server is not configured.
    if not expected_secret:
        raise HTTPException(
            status_code=503,
            detail="Internal authentication unavailable.",
        )

    # Reject missing or invalid credentials.
    if not x_internal_api_secret or not secrets.compare_digest(
        x_internal_api_secret.encode("utf-8"),
        expected_secret.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized request.",
        )
