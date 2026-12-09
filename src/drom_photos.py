#!/usr/bin/env python3
"""
Скачать все фотографии с объявления auto.drom.ru.

Использование:
    python drom_photos.py <drom_url> <parent_dir>

Пример:
    python drom_photos.py https://auto.drom.ru/moscow/kia/k8/335218963.html ./downloads

Результат:
    ./downloads/kia_k8_335218963/001.jpg, 002.jpg, ...
"""
import os
import re
import sys
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
    "Upgrade-Insecure-Requests": "1",
}

PHOTO_HREF_RE = re.compile(r"/photo/v2/[^/\"']+/gen1200\.jpg$", re.I)
PHOTO_RAW_RE = re.compile(
    r"https?://[^\"'\s]+/photo/v2/[^\"'\s]+/gen1200\.jpg", re.I
)


# ---------- URL → имя папки ----------

_SAFE_RE = re.compile(r"[^\w\-]+", re.UNICODE)


def _slug(s: str) -> str:
    return _SAFE_RE.sub("_", s).strip("_") or "x"


def listing_folder_from_url(url: str) -> str:
    """
    Из .../<город>/<марка>/<модель>/<id>.html делает "марка_модель_id".
    """
    path = urlparse(url).path
    parts = [p for p in path.split("/") if p]
    if not parts or not parts[-1].endswith(".html"):
        raise ValueError(f"Не похоже на страницу объявления: {url}")

    listing_id = parts[-1][:-len(".html")]
    if not listing_id.isdigit():
        raise ValueError(f"Не удалось выделить id из {url}")

    if len(parts) < 3:
        # fallback: только id
        return listing_id

    brand = parts[-3]
    model = parts[-2]
    return f"{_slug(brand)}_{_slug(model)}_{listing_id}"


# ---------- Сеть / парсинг ----------

def fetch_html(url: str, session: requests.Session) -> str:
    r = session.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    if not r.encoding or r.encoding.lower() in ("iso-8859-1", "ascii"):
        r.encoding = "windows-1251"
    return r.text


def extract_photo_urls(html: str, base_url: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if PHOTO_HREF_RE.search(href):
            full = urljoin(base_url, href)
            if full not in seen:
                seen.add(full)
                urls.append(full)

    for m in PHOTO_RAW_RE.finditer(html):
        full = m.group(0)
        if full not in seen:
            seen.add(full)
            urls.append(full)

    return urls


def download(url: str, path: str, session: requests.Session,
             referer: str, retries: int = 3) -> bool:
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, headers={**HEADERS, "Referer": referer}, timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            print(f"  [+] {os.path.basename(path)} ({len(r.content):,} B)")
            return True
        except Exception as e:
            if attempt < retries:
                wait = 2 ** attempt
                print(f"  [!] попытка {attempt} провалилась ({e}); "
                      f"повтор через {wait}s")
                time.sleep(wait)
            else:
                print(f"  [x] сдались на {url}: {e}")
    return False


def main() -> None:
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <drom_url> <parent_dir>")
        sys.exit(1)

    url = sys.argv[1].strip()
    parent_dir = sys.argv[2].strip()

    folder_name = listing_folder_from_url(url)
    out_dir = os.path.join(parent_dir, folder_name)
    os.makedirs(out_dir, exist_ok=True)

    session = requests.Session()
    print(f"[*] Страница : {url}")
    print(f"[*] Куда     : {os.path.abspath(out_dir)}")

    html = fetch_html(url, session)
    photos = extract_photo_urls(html, url)
    print(f"[*] Найдено фото: {len(photos)}")

    if not photos:
        print("[!] Фото не найдены — возможно, страница заблокирована "
              "или вёрстка изменилась.")
        sys.exit(2)

    for i, photo_url in enumerate(photos, 1):
        ext = os.path.splitext(photo_url.split("?")[0])[1] or ".jpg"
        download(photo_url,
                 os.path.join(out_dir, f"{i:03d}{ext}"),
                 session, referer=url)

    print(f"[✓] Готово: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()