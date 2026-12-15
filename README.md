# Threads Content Performance: What Drives Reach on a Food Review Page?

**Live dashboard:** https://tribui-analytics.github.io/threads-dashboard/  
**Regression report (R):** https://tribui-analytics.github.io/threads-dashboard/threads_regression.html

An end-to-end analytics project on my own Threads page, [@quanhquanquan](https://www.threads.com/@quanhquanquan), which reviews food and cafés in Ho Chi Minh City.
A Python pipeline pulls post- and account-level data from the official **Threads Graph API** every week. A dashboard publishes the results automatically,
and a regression analysis in **R** tests which content choices still matter after controlling for each other.

> **Business question:** which content themes, caption styles and posting times drive reach, and what should the page do differently?

## Key findings (105 posts, Jun 2025 – Oct 2026)

| | Descriptive view (dashboard) | After controls (regression) |
|---|---|---|
| **Reach concentration** | Top 10% of posts = 73% of 1.66M views | — |
| **Content theme** | Western Food strongest (median 6,010 views, n=14); Matcha & Tea among the weakest despite being the 2nd most-posted theme | Western Food ≈ 2.7× Matcha & Tea, borderline (p ≈ 0.07) |
| **Caption style** | Short hooks: 4,044 vs 2,456 median views; 0 of 42 info-card posts went viral | Effect ≈ 0 once page growth is controlled for: a **timing confound** |
| **Tone (emoji)** | 82% of viral posts use emoji vs 35% of others | **≈ 2.2× views (p ≈ 0.01)**: the one content signal that holds up |
| **Posting time** | 18–21h has the highest median | No effect after controls |
| **Page growth** | — | ≈ +11% views per post for each month of page age |

**The main lesson:** the dashboard alone suggested that short captions and evening posting drive reach. The regression showed that both
mostly reflect *when* those posts were published, as the page grew. What survives is an emotional, conversational tone, plus a lean toward savory food.

## Recommendations
1. Lean into savory food, especially Western dishes, and keep matcha as a niche series.
2. Write in an emotional, conversational tone. Caption length alone is not the lever.
3. Don't optimise around posting time. Spend the effort on content.
4. Run a controlled 6-week test (tone × theme on a fixed schedule) to remove the timing confound.
5. Restart a steady posting rhythm. Reach depends on a few outliers, so consistent attempts matter.

## How this builds on Threads Insights

This project started in the Threads Insights tab. Insights is designed for quick, ongoing monitoring: how many views and
interactions my posts get, how my followers grow, and which posts performed best. Looking at it regularly raised questions
that called for a different kind of analysis:

- **Is it the topic or the writing?** My best posts differed in both theme and caption style, so I tagged every post by theme
  and compared groups, reporting sample sizes so small groups aren't over-read.
- **Is a pattern real, or did it just happen at the same time?** Short captions looked far stronger, but I had also started
  writing them as the page grew. A regression that controls for page age showed most of that gap was timing; an emotional,
  conversational tone held up.
- **What do the biggest hits have in common?** I added a qualitative layer: the hook type and a short note on why each top post worked.
- **How does the page develop over a longer period?** The pipeline stores the full post history and snapshots followers weekly.

So the two work together: **Insights for day-to-day monitoring, this project for a deeper look at what to change in my content
strategy.** Insights also covers things this project doesn't, such as where views come from and follower vs. non-follower reach.

## How it works

| Step | File | What it does |
|---|---|---|
| Extract | `threads_fetch.py` | Pulls posts and lifetime insights (views, likes, replies, reposts, quotes, shares), daily account views, a follower snapshot and follower demographics |
| Enrich | `data/tags.csv`, `data/notes.json` | Manual content-theme labels for each post; analyst recommendations and English post descriptions |
| Analyse & publish | `build_dashboard.py` → `docs/index.html` | Engagement rate, viral tier, theme / caption / time comparisons with sample sizes, a viral wall of top-post cards, a live regression summary and auto-detected caveats; self-contained Plotly dashboard |
| Model | `analysis/threads_regression.Rmd` | OLS on log(views) with robust (HC3) SEs; Firth logistic regression for viral posts |
| Automate | `.github/workflows/refresh.yml` | GitHub Actions refreshes data and dashboard every Monday; GitHub Pages hosts it |

**Metric definitions.** Engagement = likes + replies + reposts + quotes + shares. Engagement rate = engagement ÷ views.
Viral tier = top 10% of this account's posts by views. Medians are used instead of means because views are heavily skewed.
Groups with fewer than 8 posts are flagged as low-confidence and not used for findings.

## Limitations
- **Observational data:** I chose what to post and when, so unobserved factors (photo quality, trends) can drive both content choice and reach.
- **Small sample:** 105 posts and 11 viral posts give wide confidence intervals, and the viral model is exploratory only.
- **Overlapping features:** tone (emoji) and caption style move together, so their separate effects are hard to isolate.
- Follower history only starts with the first pipeline run (Dec 2026), because the API exposes the current count only.

## Run it yourself
```bash
pip install -r requirements.txt
export THREADS_ACCESS_TOKEN="..."   # long-lived Threads token; never commit it
python threads_fetch.py             # -> data/*.csv
python build_dashboard.py           # -> docs/index.html
```
Then knit `analysis/threads_regression.Rmd` in RStudio. To test without a token, run `python make_demo_data.py && python build_dashboard.py --data data_demo`. This uses simulated data, which the dashboard flags clearly.

**Tools:** Python (pandas, requests, statsmodels, Pillow) · R (tidyverse, sandwich, lmtest, logistf) · Threads Graph API · Plotly.js · GitHub Actions · GitHub Pages
