"""
threads_fetch.py — Pull your own Threads data via the official Threads API.

Outputs (in ./data):
  posts.csv              one row per post: text, type, time, lifetime insights
  daily_views.csv        account views per day
  followers_history.csv  follower count snapshot, one row per run (builds history over time)
  demographics.csv       follower breakdown by country / city / age / gender (needs >= 100 followers)
  tags.csv               created on first run: fill in a content "category" per post (food, cafe, ...)
  ../docs/img/<id>.jpg   thumbnails of the top posts, shown as cards on the dashboard

Usage:
  export THREADS_ACCESS_TOKEN="..."      # never hard-code or commit the token
  python threads_fetch.py
"""
import csv
import io
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests
from PIL import Image

BASE = "https://graph.threads.net/v1.0"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
POST_METRICS = "views,likes,replies,reposts,quotes,shares"
EARLIEST = datetime(2024, 4, 14, tzinfo=timezone.utc)  # API has no account insights before 13 Apr 2024

TOKEN = os.environ.get("THREADS_ACCESS_TOKEN")
if not TOKEN:
    sys.exit("Set the THREADS_ACCESS_TOKEN environment variable first.")


def get(path_or_url, **params):
    url = path_or_url if path_or_url.startswith("http") else f"{BASE}/{path_or_url}"
    if not path_or_url.startswith("http"):
        params["access_token"] = TOKEN
    for attempt in range(4):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt * 5)
            continue
        raise RuntimeError(f"{r.status_code} {url}: {r.text[:300]}")
    raise RuntimeError(f"Gave up on {url}")


def paginate(path, **params):
    page = get(path, **params)
    while True:
        yield from page.get("data", [])
        nxt = page.get("paging", {}).get("next")
        if not nxt:
            break
        page = get(nxt)


# ---------- 1. Posts + per-post insights ----------
def fetch_posts():
    fields = "id,media_type,media_product_type,text,timestamp,permalink,shortcode,is_quote_post"
    rows = []
    print("Fetching posts and insights (this can take a few minutes)...", flush=True)
    for p in paginate("me/threads", fields=fields, limit=100):
        if p.get("media_type") == "REPOST_FACADE":  # reposts of other people's posts have no insights
            continue
        row = {k: p.get(k) for k in fields.split(",")}
        try:
            ins = get(f"{p['id']}/insights", metric=POST_METRICS)
            for m in ins.get("data", []):
                row[m["name"]] = m["values"][0]["value"] if m.get("values") else m.get("total_value", {}).get("value")
        except RuntimeError as e:
            print("  insights skipped for", p["id"], "-", e)
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"  {len(rows)} posts fetched...", flush=True)
        time.sleep(0.2)  # stay well inside rate limits
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, "posts.csv"), index=False)
    print(f"posts.csv: {len(df)} posts")
    return df


# ---------- 2. Account views per day ----------
def fetch_daily_views(days_back=365):
    end = datetime.now(timezone.utc)
    start = max(end - timedelta(days=days_back), EARLIEST)
    rows, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=30), end)
        res = get("me/threads_insights", metric="views",
                  since=int(cur.timestamp()), until=int(nxt.timestamp()))
        for m in res.get("data", []):
            for v in m.get("values", []):
                rows.append({"date": v["end_time"][:10], "views": v["value"]})
        cur = nxt
    df = pd.DataFrame(rows).drop_duplicates("date", keep="last").sort_values("date")
    df.to_csv(os.path.join(DATA, "daily_views.csv"), index=False)
    print(f"daily_views.csv: {len(df)} days")


# ---------- 3. Follower count snapshot (history grows with every run) ----------
def snapshot_followers():
    res = get("me/threads_insights", metric="followers_count")
    count = res["data"][0]["total_value"]["value"]
    path = os.path.join(DATA, "followers_history.csv")
    hist = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["date", "followers"])
    today = date.today().isoformat()
    hist = pd.concat([hist[hist["date"] != today], pd.DataFrame([{"date": today, "followers": count}])])
    hist.sort_values("date").to_csv(path, index=False)
    print(f"followers today: {count}")


# ---------- 4. Follower demographics ----------
def fetch_demographics():
    rows = []
    for bd in ["country", "city", "age", "gender"]:
        try:
            res = get("me/threads_insights", metric="follower_demographics", breakdown=bd)
            for b in res["data"][0]["total_value"]["breakdowns"]:
                for r in b["results"]:
                    rows.append({"breakdown": bd, "value": r["dimension_values"][0], "followers": r["value"]})
        except (RuntimeError, KeyError, IndexError) as e:
            print(f"  demographics ({bd}) unavailable - needs >= 100 followers. {e}")
            return
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "demographics.csv"), index=False)
    print("demographics.csv saved")


# ---------- 5. Tag template for manual content categories ----------
def update_tag_template(posts):
    path = os.path.join(DATA, "tags.csv")
    old = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False) if os.path.exists(path) else pd.DataFrame(columns=["id", "category", "text_preview"])
    new = posts.loc[~posts["id"].astype(str).isin(old["id"]), ["id", "text"]].copy()
    new["category"] = ""
    new["text_preview"] = new["text"].fillna("").str.replace("\n", " ").str.slice(0, 80)
    out = pd.concat([old, new[["id", "category", "text_preview"]]], ignore_index=True)
    out.to_csv(path, index=False, quoting=csv.QUOTE_NONNUMERIC, encoding="utf-8-sig")  # BOM so Excel on Mac shows Vietnamese correctly
    print(f"tags.csv: {len(new)} new posts to categorise")


# ---------- 6. Thumbnails for the top posts (shown as cards on the dashboard) ----------
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "img")


def first_image_url(post_id):
    """Return a displayable image URL for a post (first slide for carousels, cover for videos)."""
    fields = "media_type,media_url,thumbnail_url"
    try:
        p = get(post_id, fields=fields + ",children{media_type,media_url,thumbnail_url}")
    except RuntimeError:
        p = get(post_id, fields=fields)
    if p.get("media_type") == "CAROUSEL_ALBUM":
        kids = p.get("children", {}).get("data")
        if not kids:
            try:
                kids = get(f"{post_id}/children", fields=fields).get("data", [])
            except RuntimeError:
                kids = []
        for k in kids:
            url = k.get("thumbnail_url") if k.get("media_type") == "VIDEO" else k.get("media_url")
            if url:
                return url
        return None
    return p.get("thumbnail_url") if p.get("media_type") == "VIDEO" else p.get("media_url")


def fetch_top_images(posts, top_n=12, width=640):
    os.makedirs(IMG_DIR, exist_ok=True)
    top = posts.assign(views=pd.to_numeric(posts["views"], errors="coerce")).nlargest(top_n, "views")
    saved = 0
    for pid in top["id"].astype(str):
        out = os.path.join(IMG_DIR, f"{pid}.jpg")
        if os.path.exists(out):
            saved += 1
            continue
        try:
            url = first_image_url(pid)
            if not url:
                continue
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img.thumbnail((width, width * 2))       # small files keep the repo light
            img.save(out, "JPEG", quality=80)
            saved += 1
        except Exception as e:                    # an image is nice-to-have, never fatal
            print("  image skipped for", pid, "-", e)
    print(f"thumbnails: {saved}/{top_n} top posts")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    me = get("me", fields="id,username")
    print(f"Connected as @{me.get('username')}", flush=True)
    posts = fetch_posts()
    fetch_daily_views()
    snapshot_followers()
    fetch_demographics()
    update_tag_template(posts)
    fetch_top_images(posts)
    print("Done. Now run: python build_dashboard.py")
