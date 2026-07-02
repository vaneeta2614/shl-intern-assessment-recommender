"""
Scrapes the SHL product catalog (Individual Test Solutions only, type=1)
and writes data/catalog.json.

Usage:
    python scraper.py

IMPORTANT: the catalog listing at shl.com/products/product-catalog/ is a
JavaScript-rendered page — the table of assessments is populated client-side
and is NOT present in the raw HTML a plain `requests.get()` returns (this bit
me during initial testing: a requests-only version silently wrote 0 items).
We use Playwright (headless Chromium) to actually render the page before
parsing, which is why `playwright` is in requirements.txt and the Dockerfile
runs `playwright install --with-deps chromium`.

Pagination: 12 rows per page via ?start=N&type=1 (type=1 = Individual Test
Solutions; type=2 = Pre-packaged Job Solutions, out of scope per the
assignment). We walk pages until one has no new product links.
"""
import json
import re
import time
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

BASE = "https://www.shl.com"
LIST_URL = BASE + "/products/product-catalog/"
OUT_PATH = Path(__file__).parent / "data" / "catalog.json"
PRODUCT_PATH_MARKER = "/products/product-catalog/view/"

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def render_page(page, url: str, retries: int = 3) -> str:
    last_err = None
    for _ in range(retries):
        try:
            page.goto(url, wait_until="networkidle", timeout=30000)
            # Give the SPA's data fetch + render a little extra room even after
            # networkidle, since some catalog rows can populate a beat later.
            page.wait_for_timeout(800)
            return page.content()
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5)
    raise RuntimeError(f"Failed to render {url}: {last_err}")


def parse_listing_page(html: str):
    """Return [{name, url, test_type}] for every product link on a listing
    page. Deliberately NOT anchored to exact header text like "Individual
    Test Solutions" (brittle against copy/layout changes) — instead we take
    any link that points at a product detail page, which is robust as long
    as the URL scheme stays the same."""
    soup = BeautifulSoup(html, "html.parser")
    rows_out = []
    seen = set()

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if PRODUCT_PATH_MARKER not in href:
            continue
        if not href.startswith("http"):
            href = BASE + href
        if href in seen:
            continue
        name = a.get_text(strip=True)
        if not name:
            continue
        seen.add(href)

        test_type_letters = []
        tr = a.find_parent("tr")
        if tr:
            cells = tr.find_all("td")
            if cells:
                last_cell_text = cells[-1].get_text(" ", strip=True)
                test_type_letters = [c for c in last_cell_text.split() if c in TEST_TYPE_MAP]

        rows_out.append({"name": name, "url": href, "test_type": test_type_letters})
    return rows_out


def parse_detail_page(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    out = {"description": "", "job_levels": "", "languages": "", "duration": ""}

    main = soup.find("main") or soup
    paras = [p.get_text(" ", strip=True) for p in main.find_all("p")]
    paras = [p for p in paras if len(p) > 40]
    if paras:
        out["description"] = paras[0]

    text = main.get_text("\n", strip=True)
    m = re.search(r"Job level[s]?\s*:?\s*\n?(.+)", text, re.IGNORECASE)
    if m:
        out["job_levels"] = m.group(1)[:300]
    m = re.search(r"Language[s]?\s*:?\s*\n?(.+)", text, re.IGNORECASE)
    if m:
        out["languages"] = m.group(1)[:300]
    m = re.search(r"(Approximate )?[Cc]ompletion [Tt]ime.{0,40}?(\d+)\s*min", text)
    if m:
        out["duration"] = f"{m.group(2)} minutes"
    return out


def scrape(max_pages: int = 60, fetch_details: bool = True, sleep: float = 0.3):
    all_items = []
    seen_urls = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent="Mozilla/5.0 (compatible; SHLAssessmentBot/1.0)")

        start = 0
        page_num = 0
        while page_num < max_pages:
            url = f"{LIST_URL}?start={start}&type=1"
            html = render_page(page, url)
            items = parse_listing_page(html)
            new_items = [i for i in items if i["url"] not in seen_urls]
            if not new_items:
                # Either an empty/last page, or a rendering hiccup — try once
                # more before concluding we've reached the end.
                html = render_page(page, url)
                items = parse_listing_page(html)
                new_items = [i for i in items if i["url"] not in seen_urls]
                if not new_items:
                    break
            for i in new_items:
                seen_urls.add(i["url"])
            all_items.extend(new_items)
            print(f"page start={start}: +{len(new_items)} items (total {len(all_items)})")
            start += 12
            page_num += 1
            time.sleep(sleep)

        if fetch_details:
            for idx, item in enumerate(all_items):
                try:
                    html = render_page(page, item["url"])
                    item.update(parse_detail_page(html))
                except Exception as e:  # noqa: BLE001
                    print(f"  detail fetch failed for {item['url']}: {e}")
                if idx % 20 == 0:
                    print(f"  detail {idx+1}/{len(all_items)}")
                time.sleep(sleep)

        browser.close()

    for item in all_items:
        item["test_type_names"] = [TEST_TYPE_MAP.get(t, t) for t in item["test_type"]]

    OUT_PATH.parent.mkdir(exist_ok=True, parents=True)
    OUT_PATH.write_text(json.dumps(all_items, indent=2))
    print(f"Wrote {len(all_items)} items to {OUT_PATH}")
    return all_items


if __name__ == "__main__":
    scrape()

