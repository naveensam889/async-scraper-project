import asyncio
import json
import logging
from typing import Any
from urllib.parse import urlsplit

import httpx
from protego import Protego
from pydantic import ValidationError
from trafilatura import extract

from .config import LIMIT
from .models import Structure, ValidLink

logger = logging.getLogger(__name__)


def get_header(url: str) -> dict[str, str]:
    if "wikipedia.org" in url:
        return {
            "User-Agent": "CoolBot/1.0 (https://example.org/coolbot/; coolbot@example.org)"
        }
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            " (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }


async def fetch_data(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    semaphore: asyncio.Semaphore,
    retries: int = 3,
) -> httpx.Response | None:
    """Fetches a URL with concurrency control and 429 rate-limit backoff handling."""
    async with semaphore:
        for attempt in range(retries):
            try:
                response = await client.get(url, headers=headers, timeout=10.0)
                if response.status_code == 429:
                    wait_time = 2 ** (attempt + 1)
                    logger.warning(
                        f"Rate limited (429) on {url}. Retrying in {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                    continue
                return response
            except httpx.RequestError as e:
                if attempt == retries - 1:
                    logger.error(f"Network request failed for {url}: {e}")
                    return None
                await asyncio.sleep(1)
        return None


async def site_checker(
    client: httpx.AsyncClient, mul_links: ValidLink
) -> tuple[httpx.AsyncClient, list[str]]:
    """Checks robots.txt policies concurrently and filters permitted links."""
    splits = [urlsplit(str(link)) for link in mul_links.links]
    domain_roots = {f"{split.scheme}://{split.netloc}/robots.txt" for split in splits}

    semaphore = asyncio.Semaphore(LIMIT)
    tasks = [
        fetch_data(client, root_url, get_header(root_url), semaphore)
        for root_url in domain_roots
    ]

    responses = await asyncio.gather(*tasks, return_exceptions=True)
    valid_links = []

    for robots_url, item in zip(domain_roots, responses, strict=True):
        if isinstance(item, BaseException) or item is None or item.status_code != 200:
            logger.warning(f"Skipping robots.txt retrieval for {robots_url}")
            continue

        try:
            rp = Protego.parse(item.text)
            base_domain = robots_url.replace("/robots.txt", "")

            domain_links = [
                str(link)
                for link in mul_links.links
                if str(link).startswith(base_domain)
            ]

            for link in domain_links:
                path = urlsplit(link).path or "/"
                if rp.can_fetch(path, "CoolBot"):
                    valid_links.append(link)
                else:
                    logger.info(f"Blocked by robots.txt: {link}")
        except (ValueError, TypeError, AttributeError) as e:
            logger.error(f"Error parsing robots.txt for {robots_url}: {e}")

    return client, valid_links


def _extract_single_page(html: str, fallback_url: str) -> dict[str, Any] | None:
    extracted_json = extract(html, output_format="json", with_metadata=True)
    if not extracted_json:
        return None
    data: dict[str, Any] = json.loads(extracted_json)
    if not data.get("source"):
        data["source"] = fallback_url
    if not data.get("hostname"):
        data["hostname"] = urlsplit(str(data["source"])).hostname
    return data


async def web_page_retriever(
    client: httpx.AsyncClient, valid_links: list[str]
) -> list[dict[str, Any]]:
    """Downloads permitted webpages and extracts clean text metadata using Trafilatura."""
    semaphore = asyncio.Semaphore(LIMIT)
    tasks = [fetch_data(client, url, get_header(url), semaphore) for url in valid_links]

    responses = await asyncio.gather(*tasks, return_exceptions=True)
    extract_tasks = []

    for site in responses:
        if isinstance(site, BaseException) or site is None or site.status_code != 200:
            continue
        extract_tasks.append(
            asyncio.to_thread(_extract_single_page, site.text, str(site.url))
        )

    if not extract_tasks:
        return []

    results = await asyncio.gather(*extract_tasks, return_exceptions=True)
    extracted_contents: list[dict[str, Any]] = []

    for item in results:
        if isinstance(item, BaseException):
            logger.error(f"Error extracting content from webpage: {item}")
            continue
        if item is not None:
            extracted_contents.append(item)

    return extracted_contents


def validator(content: list[dict[str, Any]]) -> list[Structure]:
    """Validates raw dictionaries against the Pydantic Structure model."""
    validated_links = []
    if content and isinstance(content, list):
        for site in content:
            try:
                website = Structure.model_validate(site)
                validated_links.append(website)
            except ValidationError as e:
                title_val = site.get("title", "Untitled")
                source_val = site.get("source", "Unknown")
                logger.error(f"Validation failed for '{title_val}' ({source_val}): {e}")
                continue

    return validated_links
