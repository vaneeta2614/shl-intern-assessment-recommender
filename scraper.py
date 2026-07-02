"""
Scrapes the SHL product catalog (Individual Test Solutions only, type=1)
and writes data/catalog.json.

Usage:
    python scraper.py

The catalog page is paginated 12 rows at a time:
    https://www.shl.com/products/product-catalog/?start=0&type=1
    https://www.shl.com/products/product-catalog/?start=12&type=1
    ...
We walk pages until an empty table is returned, then visit each individual
product page to pull its description and attribute table (remote testing,
adaptive/IRT, job levels, languages) so the agent has real text to retrieve
over instead of just a name.
"""
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.shl.com"
LIST_URL = BASE + "/products/product-catalog/"
OUT_PATH = Path(__file__).parent / "data" / "catalog.json"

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

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SHLAssessmentBot/1.0; +https://example.com)"
}


def fetch(url: str, retries: int = 3) -> str:
    last_err = None
    for _ in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            return resp.text
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def parse_listing_page(html: str):
    """Return list of {name, url, test_types} for the Individual Test
    Solutions table on a single listing page. Returns [] if the table is
    absent (i.e. we've paginated past the end)."""
    soup = BeautifulSoup(html, "html.parser")
    rows_out = []

    # Find the heading cell that says "Individual Test Solutions" and then
    # walk its enclosing table.
    header_cell = None
    for th in soup.find_all(["th", "td"]):
        if th.get_text(strip=True) == "Individual Test Solutions":
            header_cell = th
            break
    if header_cell is None:
        return rows_out

    table = header_cell.find_parent("table")
    if table is None:
        return rows_out

    for tr in table.find_all("tr"):
        link = tr.find("a", href=True)
        if not link:
            continue
        name = link.get_text(strip=True)
        href = link["href"]
        if not href.startswith("http"):
            href = BASE + href
        cells = tr.find_all("td")
        test_type_letters = []
        if cells:
            last_cell_text = cells[-1].get_text(" ", strip=True)
            test_type_letters = [c for c in last_cell_text.split() if c in TEST_TYPE_MAP]
        rows_out.append({"name": name, "url": href, "test_type": test_type_letters})
    return rows_out


def parse_detail_page(html: str) -> dict:
    """Pull description + job levels + languages + remote/adaptive flags
    from an individual product page. Best-effort: falls back to empty
    strings if the layout doesn't match, since the listing data alone is
    already enough to run the agent."""
    soup = BeautifulSoup(html, "html.parser")
    out = {"description": "", "job_levels": "", "languages": "", "duration": ""}

    # Description is typically the first substantial paragraph in the main
    # content area.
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


def scrape(max_pages: int = 60, fetch_details: bool = True, sleep: float = 0.4):
    all_items = []
    seen_urls = set()
    start = 0
    page = 0
    while page < max_pages:
        url = f"{LIST_URL}?start={start}&type=1"
        html = fetch(url)
        items = parse_listing_page(html)
        if not items:
            break
        new_items = [i for i in items if i["url"] not in seen_urls]
        if not new_items:
            break
        for i in new_items:
            seen_urls.add(i["url"])
        all_items.extend(new_items)
        print(f"page start={start}: +{len(new_items)} items (total {len(all_items)})")
        start += 12
        page += 1
        time.sleep(sleep)

    if fetch_details:
        for idx, item in enumerate(all_items):
            try:
                html = fetch(item["url"])
                item.update(parse_detail_page(html))
            except Exception as e:  # noqa: BLE001
                print(f"  detail fetch failed for {item['url']}: {e}")
            if idx % 20 == 0:
                print(f"  detail {idx+1}/{len(all_items)}")
            time.sleep(sleep)

    for item in all_items:
        item["test_type_names"] = [TEST_TYPE_MAP.get(t, t) for t in item["test_type"]]

    OUT_PATH.parent.mkdir(exist_ok=True, parents=True)
    OUT_PATH.write_text(json.dumps(all_items, indent=2))
    print(f"Wrote {len(all_items)} items to {OUT_PATH}")
    return all_items


if __name__ == "__main__":
    scrape()
