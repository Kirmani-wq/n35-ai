from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    AwareDatetime,
)


class PersonalContextItem(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    text: str = Field(
        min_length=1,
        max_length=500,
    )

    dimension: Literal[
        "experiences",
        "functional-impact",
        "context-triggers",
        "behavioural-patterns",
        "emotional-patterns",
        "personal-strengths",
        "intervention-response",
        "goals-preferences",
    ] | None = None

    source: Literal[
        "confirmed_statement",
        "approved_memory",
    ]


class LongitudinalContextItem(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    text: str = Field(
        min_length=1,
        max_length=600,
    )

    signal_type: Literal[
        "mood",
        "energy",
    ]

    finding_type: Literal[
        "temporal_pattern",
        "personal_baseline",
    ]

    reference_time: AwareDatetime

    source: Literal[
        "longitudinal_pattern"
    ] = "longitudinal_pattern"

    requires_confirmation: Literal[True] = True


class PersonalContext(BaseModel):

    model_config = ConfigDict(extra="forbid")

    items: list[PersonalContextItem] = Field(
        default_factory=list,
        max_length=6,
    )

    longitudinal_items: list[
        LongitudinalContextItem
    ] = Field(
        default_factory=list,
        max_length=2,
    )
