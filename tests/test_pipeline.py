import pytest
from pydantic import ValidationError

from async_scraper_project.models import ChunkItem, Structure
from async_scraper_project.scraper import get_header, validator


def test_get_header_wikipedia() -> None:
    headers = get_header("https://en.wikipedia.org/wiki/Python")
    assert "CoolBot" in headers["User-Agent"]


@pytest.mark.parametrize(
    ("payload", "expected_valid_count"),
    [
        pytest.param(
            [{"text": "hello", "source": "https://example.com"}],
            1,
            id="valid-minimal-payload",
        ),
        pytest.param(
            [{"text": "", "source": "https://example.com"}],
            0,
            id="empty-text-payload",
        ),
        pytest.param(
            [{"text": "hello", "source": "not-a-url"}],
            0,
            id="invalid-url-schema",
        ),
        pytest.param(
            [{"title": "Noisy", "hostname": "example.com"}],
            0,
            id="missing-required-fields",
        ),
    ],
)
def test_validator_failure_modes(
    payload: list[dict[str, object]], expected_valid_count: int
) -> None:
    valid = validator(payload)
    assert len(valid) == expected_valid_count
    for item in valid:
        assert isinstance(item, Structure)


def test_chunk_item_rejects_truncated_empty_chunk() -> None:
    with pytest.raises(ValidationError):
        ChunkItem(
            text="",
            source="https://example.com/article",
            chunk_index=0,
            token_count=0,
        )
