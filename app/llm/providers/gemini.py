import time

from google.genai import types

from app.core.ai_client import client

from app.llm.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    LLMProviderError,
)


class GeminiProvider(BaseLLMProvider):

    @property
    def provider_name(self) -> str:
        return "gemini"

    def generate(
        self,
        request: LLMRequest,
        model: str,
    ) -> LLMResponse:

        started_at = time.perf_counter()

        try:
            contents = [
                types.Content(
                    role=(
                        "model"
                        if message.role == "assistant"
                        else "user"
                    ),
                    parts=[
                        types.Part.from_text(
                            text=message.content
                        )
                    ],
                )
                for message in request.messages
            ]

            config = {
                "system_instruction": request.system_instruction,
                "temperature": request.temperature,
                "max_output_tokens": request.max_output_tokens,
            }

            if request.response_format == "json":
                config["response_mime_type"] = "application/json"

                if request.response_schema is not None:
                    config["response_json_schema"] = (
                        request.response_schema
                    )

            result = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**config),
            )

            text = result.text

            if not text or not text.strip():
                raise LLMProviderError(
                    "Gemini returned an empty response."
                )

            usage = getattr(
                result, "usage_metadata", None
            )

            candidates = getattr(
                result, "candidates", None
            )

            finish_reason = None

            if candidates:
                reason = candidates[0].finish_reason
                finish_reason = (
                    str(reason)
                    if reason is not None
                    else None
                )

            if finish_reason not in (
                "STOP",
                "FinishReason.STOP",
            ):
                raise LLMProviderError(
                    "Gemini response incomplete or blocked: "
                    + str(finish_reason)
                )

            return LLMResponse(
                text=text,
                provider=self.provider_name,
                model=model,
                input_tokens=getattr(
                    usage, "prompt_token_count", None
                ),
                output_tokens=getattr(
                    usage, "candidates_token_count", None
                ),
                latency_ms=(
                    time.perf_counter() - started_at
                ) * 1000,
                finish_reason=finish_reason,
            )

        except LLMProviderError:
            raise

        except Exception as exc:
            code = getattr(exc, "code", None)
            status = getattr(exc, "status", None)

            raise LLMProviderError(
                f"Gemini generation failed: "
                f"{type(exc).__name__} | "
                f"HTTP={code} | Status={status}"
            ) from None
