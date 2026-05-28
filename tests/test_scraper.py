from src.ingestion.web_scraper import ScrapedPage, ScrapeError, _normalize_url


def test_normalize_url_strips_trailing_slash():
    assert _normalize_url("https://example.com/page/") == "https://example.com/page"


def test_normalize_url_removes_fragment():
    assert _normalize_url("https://example.com/page#section") == "https://example.com/page"


def test_scraped_page_dataclass():
    page = ScrapedPage(
        url="https://example.com",
        title="Example",
        content="Hello world",
        word_count=2,
    )
    assert page.url == "https://example.com"
    assert page.word_count == 2
    assert page.scraped_at


def test_scrape_error_has_url_and_reason():
    err = ScrapeError("https://example.com", "403 Forbidden")
    assert err.url == "https://example.com"
    assert err.reason == "403 Forbidden"
    assert "403" in str(err)
