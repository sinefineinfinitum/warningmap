"""Language detection for Russian and Ukrainian messages."""

from src.storage.models import DetectedLanguage

UKRAINIAN_SPECIFIC_CHARS = frozenset(
    {
        "є",
        "і",
        "ї",
        "Ґ",
        "ґ",
    }
)

RUSSIAN_SPECIFIC_INDICATORS = frozenset(
    {
        "ё",
    }
)

CYRILLIC_RANGE = range(0x0400, 0x04FF)


def is_cyrillic(text: str) -> bool:
    return any(ord(c) in CYRILLIC_RANGE for c in text)


def count_ukrainian_chars(text: str) -> int:
    return sum(1 for c in text if c in UKRAINIAN_SPECIFIC_CHARS)


def count_russian_chars(text: str) -> int:
    return sum(1 for c in text if c in RUSSIAN_SPECIFIC_INDICATORS)


def detect_language(text: str) -> DetectedLanguage:
    if not text or not text.strip():
        return DetectedLanguage.UNKNOWN

    if not is_cyrillic(text):
        return DetectedLanguage.UNKNOWN

    ua_count = count_ukrainian_chars(text)
    ru_count = count_russian_chars(text)

    if ua_count >= 2:
        return DetectedLanguage.UKRAINIAN

    cyrillic_count = sum(1 for c in text if ord(c) in CYRILLIC_RANGE)
    if cyrillic_count > 5 and ua_count == 0 and ru_count == 0:
        return DetectedLanguage.RUSSIAN

    if ua_count > ru_count:
        return DetectedLanguage.UKRAINIAN

    return DetectedLanguage.RUSSIAN


class LanguageDetector:
    def detect(self, text: str) -> DetectedLanguage:
        return detect_language(text)

    def detect_batch(self, texts: list[str]) -> list[DetectedLanguage]:
        return [self.detect(t) for t in texts]
