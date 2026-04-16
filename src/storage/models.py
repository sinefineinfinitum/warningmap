"""Pydantic models for all entities."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class FeedbackType(str, Enum):
    GEOLOCATION = "geolocation"
    SENTIMENT = "sentiment"


class MessageState(str, Enum):
    PENDING = "PENDING"
    EMBEDDING = "EMBEDDING"
    EXTRACTING = "EXTRACTING"
    CLASSIFYING = "CLASSIFYING"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


class DetectedLanguage(str, Enum):
    RUSSIAN = "russian"
    UKRAINIAN = "ukrainian"
    UNKNOWN = "unknown"


class GeoPointState(str, Enum):
    EXTRACTED = "EXTRACTED"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    AUTO_APPROVED = "AUTO_APPROVED"


class District(BaseModel):
    id: str
    name: str
    parent_region: Optional[str] = None
    boundary: Optional[dict] = None
    metadata: dict = Field(default_factory=dict)


class Chat(BaseModel):
    id: str
    title: str
    district_id: str
    created_at: datetime
    message_count: int = 0
    metadata: dict = Field(default_factory=dict)


class Message(BaseModel):
    id: str
    chat_id: str
    text: str
    timestamp: datetime
    sentiment: Optional[Sentiment] = None
    sentiment_confidence: Optional[float] = None
    language: Optional[DetectedLanguage] = None
    reply_to_id: Optional[str] = None
    root_geopoint_id: Optional[str] = None
    embedding: Optional[list[float]] = None
    processed_at: Optional[datetime] = None
    state: MessageState = MessageState.PENDING

    @field_validator("sentiment_confidence")
    @classmethod
    def validate_confidence(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("sentiment_confidence must be between 0.0 and 1.0")
        return v


class GeolocationPoint(BaseModel):
    id: str
    message_id: str
    chat_id: str
    district_id: str
    address: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    raw_location: str
    confidence: float = Field(ge=0.0, le=1.0)
    verified: bool = False
    state: GeoPointState = GeoPointState.EXTRACTED
    created_at: datetime

    @field_validator("latitude")
    @classmethod
    def validate_latitude(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (-90.0 <= v <= 90.0):
            raise ValueError("latitude must be between -90.0 and 90.0")
        return v

    @field_validator("longitude")
    @classmethod
    def validate_longitude(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (-180.0 <= v <= 180.0):
            raise ValueError("longitude must be between -180.0 and 180.0")
        return v


class UserFeedback(BaseModel):
    id: str
    message_id: str
    feedback_type: FeedbackType
    original_value: str
    corrected_value: str
    user_id: str
    created_at: datetime
    used_for_training: bool = False
