"""Input validation utilities for security hardening."""

import re
from typing import Optional


def sanitize_string(value: str, max_length: int = 10000) -> str:
    if not isinstance(value, str):
        return ""
    return value[:max_length].strip()


def validate_chat_id(chat_id: str) -> bool:
    if not chat_id:
        return False
    try:
        int(chat_id)
        return True
    except (ValueError, TypeError):
        return False


def validate_message_id(message_id: str) -> bool:
    if not message_id:
        return False
    return len(message_id) <= 100 and message_id.replace("-", "").replace("_", "").isalnum()


def validate_sentiment(value: str) -> bool:
    return value in ("positive", "negative", "neutral")


def validate_language(value: str) -> bool:
    return value in ("russian", "ukrainian", "unknown")


def validate_district_id(district_id: str) -> bool:
    if not district_id:
        return False
    return len(district_id) <= 50 and re.match(r"^[\w\-]+$", district_id) is not None


def validate_coordinates(latitude: Optional[float], longitude: Optional[float]) -> bool:
    if latitude is None or longitude is None:
        return True
    return -90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0


def validate_confidence(confidence: float) -> bool:
    return 0.0 <= confidence <= 1.0


class InputValidator:
    @staticmethod
    def sanitize_message_text(text: str) -> str:
        return sanitize_string(text)

    @staticmethod
    def validate_chat_id(chat_id: str) -> bool:
        return validate_chat_id(chat_id)

    @staticmethod
    def validate_message_id(message_id: str) -> bool:
        return validate_message_id(message_id)

    @staticmethod
    def validate_sentiment(value: str) -> bool:
        return validate_sentiment(value)

    @staticmethod
    def validate_language(value: str) -> bool:
        return validate_language(value)

    @staticmethod
    def validate_district_id(district_id: str) -> bool:
        return validate_district_id(district_id)

    @staticmethod
    def validate_coordinates(latitude: Optional[float], longitude: Optional[float]) -> bool:
        return validate_coordinates(latitude, longitude)

    @staticmethod
    def validate_confidence(confidence: float) -> bool:
        return validate_confidence(confidence)
