"""Tests for geolocation accuracy benchmark."""

import pytest
from src.extraction.geopoint import GeolocationExtractor
from src.extraction.language import detect_language
from src.storage.models import Message, DetectedLanguage
from datetime import datetime


RUSSIAN_TEST_CASES = [
    ("на улице Ленина", "ул. Ленина"),
    ("в парке Горького", "Парк Горького"),
    ("яма на Пушкина 15", "ул. Пушкина, 15"),
    ("метро Кропоткинская", "метро Кропоткинская"),
    ("проспект Независимости 10", "проспект Независимости, 10"),
]

UKRAINIAN_TEST_CASES = [
    ("на вулиці Шевченка", "вул. Шевченка"),
    ("в парку ім. Тараса Шевченка", "Парк ім. Тараса Шевченка"),
    ("метро Хрещатик", "метро Хрещатик"),
    ("проспект Незалежності 5", "проспект Незалежності, 5"),
]


class TestGeolocationAccuracy:
    """Tests for geolocation extraction accuracy against labeled test dataset."""

    @pytest.fixture
    def extractor(self):
        return GeolocationExtractor()

    def test_russian_location_extraction_accuracy(self, extractor):
        """Test geolocation extraction accuracy for Russian messages."""
        total = len(RUSSIAN_TEST_CASES)
        correct = 0

        for input_text, expected_location in RUSSIAN_TEST_CASES:
            locations = extractor.extract_locations(input_text)
            if locations:
                extracted = locations[0].get("raw_location", "")
                if (
                    expected_location.lower() in extracted.lower()
                    or extracted.lower() in expected_location.lower()
                ):
                    correct += 1

        accuracy = correct / total if total > 0 else 0.0
        assert accuracy >= 0.85, f"Russian accuracy {accuracy:.2%} below 85% threshold"

    def test_ukrainian_location_extraction_accuracy(self, extractor):
        """Test geolocation extraction accuracy for Ukrainian messages."""
        total = len(UKRAINIAN_TEST_CASES)
        correct = 0

        for input_text, expected_location in UKRAINIAN_TEST_CASES:
            locations = extractor.extract_locations(input_text)
            if locations:
                extracted = locations[0].get("raw_location", "")
                if (
                    expected_location.lower() in extracted.lower()
                    or extracted.lower() in expected_location.lower()
                ):
                    correct += 1

        accuracy = correct / total if total > 0 else 0.0
        assert accuracy >= 0.85, f"Ukrainian accuracy {accuracy:.2%} below 85% threshold"

    def test_language_parity(self, extractor):
        """Test that extraction accuracy is within 5% between Russian and Ukrainian."""
        ru_correct = sum(1 for text, _ in RUSSIAN_TEST_CASES if extractor.extract_locations(text))
        ua_correct = sum(1 for text, _ in UKRAINIAN_TEST_CASES if extractor.extract_locations(text))

        ru_accuracy = ru_correct / len(RUSSIAN_TEST_CASES)
        ua_accuracy = ua_correct / len(UKRAINIAN_TEST_CASES)
        difference = abs(ru_accuracy - ua_accuracy)

        assert difference <= 0.05, f"Accuracy difference {difference:.2%} exceeds 5% threshold"

    def test_confidence_threshold(self):
        """Test confidence threshold for auto-approval."""
        from src.extraction.geopoint import get_confidence_threshold

        threshold = get_confidence_threshold()
        assert 0.0 <= threshold <= 1.0, "Confidence threshold must be between 0 and 1"
        assert threshold >= 0.5, "Confidence threshold should be at least 0.5 for quality"

    def test_empty_text_handling(self, extractor):
        """Test that empty text returns no locations."""
        locations = extractor.extract_locations("")
        assert locations == []

    def test_deleted_message_handling(self, extractor):
        """Test that deleted message text is handled correctly."""
        from src.extraction.geopoint import DELETED_MESSAGE_TEXT

        locations = extractor.extract_locations(DELETED_MESSAGE_TEXT)
        assert locations == []


class TestLanguageDetection:
    """Tests for language detection accuracy."""

    def test_russian_detection(self):
        """Test Russian language detection."""
        assert detect_language("Привет, как дела?") == DetectedLanguage.RUSSIAN
        assert detect_language("Москва - столица России") == DetectedLanguage.RUSSIAN

    def test_ukrainian_detection(self):
        """Test Ukrainian language detection."""
        assert detect_language("Привіт, як справи?") == DetectedLanguage.UKRAINIAN
        assert detect_language("Київ - столиця України") == DetectedLanguage.UKRAINIAN
        assert detect_language("Це місто") == DetectedLanguage.UKRAINIAN

    def test_unknown_detection(self):
        """Test unknown language detection."""
        assert detect_language("") == DetectedLanguage.UNKNOWN
        assert detect_language("Hello world") == DetectedLanguage.UNKNOWN
        assert detect_language("   ") == DetectedLanguage.UNKNOWN

    def test_language_detection_accuracy(self):
        """Test language detection accuracy target of 95%."""
        russian_samples = [
            "Сегодня хорошая погода",
            "Метро работает до полуночи",
            "Парк закрыт на реконструкцию",
            "Дом на Пушкина требует ремонта",
            "Проспект Независимости в центре",
            "Магазин на углу улицы",
            "Школа рядом с домом",
            "Больница за три квартала",
        ]
        ukrainian_samples = [
            "Сьогодні гарна погода",
            "Метро працює до опівночі",
            "Парк зачинений на реконструкцію",
            "Будинок на Пушкіна потребує ремонту",
            "Проспект Незалежності в центрі",
            "Магазин на розі вулиці",
            "Школа поруч з домом",
            "Лікарня за три квартали",
        ]

        ru_correct = sum(
            1 for s in russian_samples if detect_language(s) == DetectedLanguage.RUSSIAN
        )
        ua_correct = sum(
            1 for s in ukrainian_samples if detect_language(s) == DetectedLanguage.UKRAINIAN
        )

        total = len(russian_samples) + len(ukrainian_samples)
        correct = ru_correct + ua_correct
        accuracy = correct / total

        assert accuracy >= 0.95, f"Language detection accuracy {accuracy:.2%} below 95% target"
