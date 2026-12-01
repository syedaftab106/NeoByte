"""Recrawl the configured JNNCE site scope and preserve prior pages safely."""

from __future__ import annotations

import hashlib
import json
import posixpath
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
import xml.etree.ElementTree as ET

import requests
from bs4 import BeautifulSoup

try:
    from .pipeline_io import atomic_write_json
except ImportError:  # Support running this script directly from the project root.
    from pipeline_io import atomic_write_json


START_URL = "https://jnnce.ac.in/jnndemo/"
ROOT_URL = "https://jnnce.ac.in/"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = PROJECT_ROOT / "scraper" / "jnnce_raw_data.json"
REPORT_FILE = PROJECT_ROOT / "scraper" / "crawl_report.json"
USER_AGENT = "NeoByteJNNCEAssistant/1.0"
HEADERS = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.5"}
EXCLUDED_EXTENSIONS = {
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".doc", ".docx",
    ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".mp4", ".mp3", ".wav", ".avi",
}
TRACKING_PARAMETERS = {"fbclid", "gclid", "mc_cid", "mc_eid"}
RETRYABLE_STATUSES = {408, 425, 429, 500, 502, 503, 504}
RETRIES = 3
TIMEOUT = (8, 25)
REQUEST_DELAY_SECONDS = 0.5
MAX_PAGES = 600


def canonical_page_url(url: str, base_url: str = START_URL) -> str | None:
    """Normalize an in-scope HTML URL; return None for other hosts/paths/assets."""
    absolute = urljoin(base_url, url.strip())
    parsed = urlsplit(absolute)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if host != "jnnce.ac.in" or parsed.scheme.lower() not in {"http", "https"}:
        return None
    path = posixpath.normpath(parsed.path or "/")
    if not path.startswith("/"):
        path = "/" + path
    if path != "/jnndemo" and not path.startswith("/jnndemo/"):
        return None
    if path == "/jnndemo":
        path = "/jnndemo/"
    elif parsed.path.endswith("/"):
        path += "/"
    if Path(path).suffix.lower() in EXCLUDED_EXTENSIONS:
        return None
    query = [
        (key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMETERS
    ]
    return urlunsplit(("https", "jnnce.ac.in", path, urlencode(sorted(query)), ""))


def extract_links(html: str, current_url: str) -> set[str]:
    """Collect only canonical JNNCE HTML pages under the configured site path."""
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for tag in soup.find_all("a", href=True):
        canonical = canonical_page_url(tag["href"], current_url)
        if canonical:
            links.add(canonical)
    return links


def extract_asset_links(html: str, current_url: str) -> set[str]:
    """Return in-scope links intentionally excluded from the HTML text index."""
    soup = BeautifulSoup(html, "html.parser")
    assets = set()
    for tag in soup.find_all("a", href=True):
        absolute = urljoin(current_url, tag["href"].strip())
        parsed = urlsplit(absolute)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        path = posixpath.normpath(parsed.path or "/")
        if host != "jnnce.ac.in" or parsed.scheme.lower() not in {"http", "https"}:
            continue
        if path != "/jnndemo" and not path.startswith("/jnndemo/"):
            continue
        if Path(path).suffix.lower() in EXCLUDED_EXTENSIONS:
            assets.add(urlunsplit(("https", "jnnce.ac.in", path, parsed.query, "")))
    return assets


def extract_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "noscript", "nav", "footer"]):
        element.decompose()
    document_title = soup.title.get_text(" ", strip=True) if soup.title else ""
    page_heading = next(
        (
            heading.get_text(" ", strip=True)
            for heading in soup.find_all(["h1", "h2"])
            if heading.get_text(" ", strip=True)
        ),
        "",
    )
    # Many JNNCE pages share one browser title. Prefer a visible page heading
    # so source cards identify the actual page while retaining a safe fallback.
    title = page_heading or document_title
    lines = [line.strip() for line in soup.get_text(separator="\n", strip=True).splitlines() if line.strip()]
    return title, "\n".join(lines)


def request_with_retries(session: requests.Session, url: str) -> requests.Response:
    """Fetch serially with bounded retries for transient status/network failures."""
    last_error: Exception | None = None
    for attempt in range(RETRIES + 1):
        try:
            response = session.get(url, timeout=TIMEOUT, allow_redirects=True)
            if response.status_code not in RETRYABLE_STATUSES or attempt == RETRIES:
                return response
            retry_after = response.headers.get("Retry-After", "")
            response.close()
            try:
                delay = min(30.0, max(0.0, float(retry_after))) if retry_after else 2 ** attempt
            except ValueError:
                delay = 2 ** attempt
            time.sleep(delay)
        except requests.RequestException as error:
            last_error = error
            if attempt == RETRIES:
                raise
            time.sleep(2 ** attempt)
    if last_error:
        raise last_error
    raise requests.RequestException("The request did not return a response.")


def read_robots(session: requests.Session) -> tuple[RobotFileParser, list[str]]:
    robots_url = urljoin(ROOT_URL, "robots.txt")
    response = request_with_retries(session, robots_url)
    if response.status_code in {404, 410}:
        parser = RobotFileParser()
        parser.parse([])
        return parser, []
    if response.status_code in {401, 403}:
        parser = RobotFileParser()
        parser.parse(["User-agent: *", "Disallow: /"])
        return parser, []
    response.raise_for_status()
    lines = response.text.splitlines()
    parser = RobotFileParser()
    parser.set_url(robots_url)
    parser.parse(lines)
    sitemaps = [
        line.split(":", 1)[1].strip()
        for line in lines if line.strip().lower().startswith("sitemap:")
    ]
    return parser, sitemaps


def sitemap_urls(
    session: requests.Session, sitemap: str, visited: set[str] | None = None,
) -> set[str]:
    """Read sitemap URLs but retain only pages inside the existing site scope."""
    visited = visited if visited is not None else set()
    if sitemap in visited or len(visited) >= 20:
        return set()
    visited.add(sitemap)
    found: set[str] = set()
    try:
        response = request_with_retries(session, sitemap)
        if response.status_code in {404, 410}:
            return found
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except (requests.RequestException, ET.ParseError):
        return found
    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    if root.tag.endswith("sitemapindex"):
        for entry in root.findall("sm:sitemap/sm:loc", namespace)[:20]:
            nested = entry.text or ""
            if urlsplit(nested).hostname in {"jnnce.ac.in", "www.jnnce.ac.in"}:
                found.update(sitemap_urls(session, nested, visited))
    else:
        for entry in root.findall("sm:url/sm:loc", namespace):
            canonical = canonical_page_url(entry.text or "")
            if canonical:
                found.add(canonical)
    return found


def _load_previous_pages() -> tuple[dict[str, dict], bool]:
    if not OUTPUT_FILE.exists():
        return {}, True
    try:
        raw = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("saved raw data must be a JSON array")
        previous = {}
        for page in raw:
            if not isinstance(page, dict) or not page.get("url"):
                continue
            key = canonical_page_url(str(page["url"]))
            if key:
                previous[key] = page
        return previous, True
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Saved crawl data could not be parsed; refusing to overwrite it: {error}")
        return {}, False


def crawl_site(max_pages: int = MAX_PAGES) -> tuple[list[dict], dict]:
    previous, previous_ok = _load_previous_pages()
    if not previous_ok:
        raise RuntimeError("The previous raw dataset is invalid; no crawl was started.")

    session = requests.Session()
    session.headers.update(HEADERS)
    robots, sitemaps = read_robots(session)
    queue = deque([START_URL, *sorted(previous)])
    for sitemap in sitemaps:
        queue.extend(sorted(sitemap_urls(session, sitemap)))
    discovered = set(queue)
    visited: set[str] = set()
    pages_by_url: dict[str, dict] = {}
    excluded_by_robots: list[str] = []
    failures: list[dict[str, str | int]] = []
    excluded_resources: set[str] = set()
    fetched_at = datetime.now(timezone.utc).isoformat()

    while queue and len(visited) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        if not robots.can_fetch(USER_AGENT, url):
            excluded_by_robots.append(url)
            old = previous.get(url)
            if old:
                pages_by_url[url] = {
                    **old, "url": url, "fetch_status": "stale",
                    "fetch_error": "disallowed_by_robots", "checked_at": fetched_at,
                }
            continue
        try:
            response = request_with_retries(session, url)
            status = response.status_code
            if status in {404, 410}:
                old = previous.get(url, {})
                if old:
                    pages_by_url[url] = {
                        **old, "url": url, "fetch_status": "unavailable",
                        "fetch_error": f"HTTP {status}", "checked_at": fetched_at,
                    }
                failures.append({"url": url, "status": status, "reason": "gone"})
                continue
            if status != 200:
                old = previous.get(url)
                if old:
                    pages_by_url[url] = {
                        **old, "url": url, "fetch_status": "stale",
                        "fetch_error": f"HTTP {status}", "checked_at": fetched_at,
                    }
                failures.append({"url": url, "status": status, "reason": "http_error"})
                continue
            content_type = response.headers.get("Content-Type", "").lower()
            if "html" not in content_type and not response.text.lstrip().lower().startswith(("<!doctype html", "<html")):
                excluded_resources.add(url)
                continue
            title, content = extract_text(response.text)
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            old = previous.get(url, {})
            pages_by_url[url] = {
                "url": url,
                "title": title or old.get("title") or url,
                "content": content,
                "fetch_status": "available",
                "fetched_at": fetched_at,
                "content_sha256": digest,
            }
            excluded_resources.update(extract_asset_links(response.text, url))
            for linked_url in extract_links(response.text, url):
                if linked_url not in discovered:
                    discovered.add(linked_url)
                    queue.append(linked_url)
        except requests.RequestException as error:
            old = previous.get(url)
            if old:
                pages_by_url[url] = {
                    **old, "url": url, "fetch_status": "stale",
                    "fetch_error": type(error).__name__, "checked_at": fetched_at,
                }
            failures.append({"url": url, "reason": type(error).__name__})
        if queue and REQUEST_DELAY_SECONDS > 0:
            time.sleep(REQUEST_DELAY_SECONDS)

    # A failed root fetch means the crawl could not revalidate the configured site.
    root_key = canonical_page_url(START_URL)
    if not any(page.get("fetch_status") == "available" for url, page in pages_by_url.items() if url == root_key):
        raise RuntimeError("The configured JNNCE start page was not fetched; existing source files were left unchanged.")

    capped = bool(queue)
    for url in sorted(set(previous) - set(pages_by_url)):
        old = previous[url]
        pages_by_url[url] = {
            **old, "url": url, "fetch_status": "stale",
            "fetch_error": "not_reached_before_page_cap", "checked_at": fetched_at,
        }

    pages = sorted(pages_by_url.values(), key=lambda page: page["url"])
    unavailable = [page["url"] for page in pages if page.get("fetch_status") == "unavailable"]
    stale = [page["url"] for page in pages if page.get("fetch_status") == "stale"]
    new_urls = sorted(set(pages_by_url) - set(previous))
    updated_urls = sorted(
        url for url in set(pages_by_url) & set(previous)
        if pages_by_url[url].get("fetch_status") == "available"
        and (
            pages_by_url[url].get("content") != previous[url].get("content")
            or pages_by_url[url].get("title") != previous[url].get("title")
        )
    )
    unchanged_urls = sorted(
        url for url in set(pages_by_url) & set(previous)
        if pages_by_url[url].get("fetch_status") == "available"
        and (
            pages_by_url[url].get("content") == previous[url].get("content")
            and pages_by_url[url].get("title") == previous[url].get("title")
        )
    )
    report = {
        "started_at": fetched_at,
        "scope": START_URL,
        "max_pages": max_pages,
        "discovered_pages": len(discovered),
        "attempted_pages": len(visited),
        "successfully_scraped": sum(page.get("fetch_status") == "available" for page in pages),
        "failed_attempts": len(failures),
        "new_pages": len(new_urls),
        "updated_pages": len(updated_urls),
        "unchanged_pages": len(unchanged_urls),
        "retained_stale_pages": len(stale),
        "marked_unavailable_pages": len(unavailable),
        "excluded_non_html_resources": len(excluded_resources),
        "excluded_resource_urls": sorted(excluded_resources),
        "robots_disallowed_pages": excluded_by_robots,
        "page_cap_reached": capped,
        "crawl_complete": not capped and not excluded_by_robots,
        "new_urls": new_urls,
        "updated_urls": updated_urls,
        "unavailable_urls": unavailable,
        "stale_urls": stale,
        "failures": failures,
    }
    return pages, report


def main() -> int:
    print(f"Crawling configured source scope: {START_URL}")
    try:
        pages, report = crawl_site()
    except (requests.RequestException, RuntimeError) as error:
        print(f"Crawl stopped safely: {error}")
        return 1
    atomic_write_json(OUTPUT_FILE, pages)
    atomic_write_json(REPORT_FILE, report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"new_urls", "updated_urls", "unavailable_urls", "stale_urls", "failures", "robots_disallowed_pages"}}, indent=2))
    print(f"Detailed crawl report: {REPORT_FILE}")
    return 2 if report["page_cap_reached"] or report["robots_disallowed_pages"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
