"""Generate SIMULATED data in ./data_demo to test the dashboard before real API data exists.
Never present this data as real. Usage: python make_demo_data.py && python build_dashboard.py --data data_demo"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_demo")
os.makedirs(out, exist_ok=True)

n = 160
cats = ["Café review", "Street food", "Restaurant review", "Price / budget tips", "Lifestyle"]
fmts = ["TEXT_POST", "IMAGE", "CAROUSEL_ALBUM", "VIDEO"]
start = pd.Timestamp("2026-03-01", tz="Asia/Ho_Chi_Minh")
days = np.sort(rng.integers(0, 288, n))
hours = rng.choice([7, 8, 11, 12, 13, 17, 19, 20, 21, 22], n)
ts = [start + pd.Timedelta(days=int(d), hours=int(h), minutes=int(rng.integers(0, 60))) for d, h in zip(days, hours)]
cat = rng.choice(cats, n, p=[.3, .25, .2, .15, .1])
fmt = rng.choice(fmts, n, p=[.3, .35, .25, .1])
q = rng.random(n) < .35
lift = (1 + .8 * (cat == "Price / budget tips") + .4 * (cat == "Street food") + .6 * (fmt == "CAROUSEL_ALBUM")
        + .3 * q + .5 * np.isin(hours, [19, 20, 21]) + days / 300)
views = np.round(rng.lognormal(7.2, .8, n) * lift).astype(int)
er = np.clip(rng.normal(.055, .02, n) * (1 + .3 * q), .005, .2)
eng = views * er
posts = pd.DataFrame({
    "id": [str(10**17 + i) for i in range(n)], "media_type": fmt, "media_product_type": "THREADS",
    "text": [f"[demo] {c} post #{i}" + (" - what do you think?" if qq else "") for i, (c, qq) in enumerate(zip(cat, q))],
    "timestamp": [t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S+0000") for t in ts],
    "permalink": "", "shortcode": "", "is_quote_post": False, "views": views,
    "likes": np.round(eng * .7).astype(int), "replies": np.round(eng * .15).astype(int),
    "reposts": np.round(eng * .07).astype(int), "quotes": np.round(eng * .02).astype(int), "shares": np.round(eng * .06).astype(int)})
posts.to_csv(os.path.join(out, "posts.csv"), index=False)
pd.DataFrame({"id": posts["id"], "category": cat, "text_preview": posts["text"]}).to_csv(os.path.join(out, "tags.csv"), index=False)

d = pd.date_range("2026-03-01", "2026-12-14")
base = 900 + np.arange(len(d)) * 6
pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "views": np.round(base * rng.lognormal(0, .35, len(d))).astype(int)}) \
    .to_csv(os.path.join(out, "daily_views.csv"), index=False)
w = pd.date_range("2026-09-07", "2026-12-14", freq="7D")
pd.DataFrame({"date": w.strftime("%Y-%m-%d"), "followers": (3100 + np.cumsum(rng.integers(30, 120, len(w)))).astype(int)}) \
    .to_csv(os.path.join(out, "followers_history.csv"), index=False)
dem = [("country", c, v) for c, v in [("VN", 2900), ("DE", 140), ("US", 90), ("AU", 60), ("JP", 40)]] + \
      [("age", a, v) for a, v in [("18-24", 1500), ("25-34", 1300), ("35-44", 330), ("45-54", 80), ("13-17", 40)]] + \
      [("gender", g, v) for g, v in [("F", 2100), ("M", 1100)]]
pd.DataFrame(dem, columns=["breakdown", "value", "followers"]).to_csv(os.path.join(out, "demographics.csv"), index=False)
print("Demo data written to", out)
