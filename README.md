# Threads Content Performance: What Drives Reach on a Food Review Page?

**Live dashboard:** https://tribui-analytics.github.io/threads-dashboard/  
**Regression report (R):** https://tribui-analytics.github.io/threads-dashboard/threads_regression.html

An end-to-end analytics project on my own Threads page, [@quanhquanquan](https://www.threads.com/@quanhquanquan), which reviews food and cafés in Ho Chi Minh City.
A Python pipeline pulls post- and account-level data from the official **Threads Graph API** every week. A dashboard publishes the results automatically,
and a regression analysis in **R** tests which content choices still matter after controlling for each other.

> **Business question:** which content characteristics are associated with higher reach, and what should the page test next?

All data is real (my own account, via the official Threads API). Results are associations from observational data, not causal effects.

## Key findings (105 posts, Jun 2025 – Oct 2026)

| | Descriptive | Adjusted (regression, 95% CI) |
|---|---|---|
| **Reach concentration** | Top 10% of posts = 73% of 1.66M views | — |
| **Caption type** | Emotional hooks: median 8,211 views vs 2,298 for informational captions | Conversational hooks ≈ **+230%** (+70% to +530%) |
| **Theme** | Western Food strongest (median 6,010, n=14) | ≈ +170% vs Matcha & Tea, wide interval (+10% to +550%) |
| **Emoji** | 82% of viral posts use emoji vs 35% of others | ≈ +90%, likely a proxy for an expressive, conversational style |
| **Caption length, posting time, page age** | Shorter captions and 18–21h look better | No clear association after controls |
| **Engagement quality** | Hooks win views and shares per view | Promotional and personal-story captions draw more replies per view |

**What changed in v2 (Dec 2026).** Version 1 measured caption style with a formatting proxy (captions with "★" venue
details vs. without) and concluded that the short-caption advantage was mostly a timing effect. After an external review,
every caption was hand-classified by writing style. With the better measure, the conclusion reversed: conversational hooks
stay strongly associated with reach after all controls, and page age no longer explains the gap.

## What to test next
1. **Hook vs. informational captions:** alternate them for 6 weeks on comparable posts (same theme and time slot) and compare views at day 7.
2. **More savory dishes:** raise their share without dropping matcha, and track whether Western Food's median holds as n grows.
3. **Goal per post:** judge awareness posts on views and conversation posts on replies per 1,000 views.
4. **Schedule:** keep it consistent and put the effort into the opening line rather than the posting time.

## How this builds on Threads Insights

This project started in the Threads Insights tab. Insights is designed for quick, ongoing monitoring: how many views and
interactions my posts get, how my followers grow, and which posts performed best. Looking at it regularly raised questions
that called for a different kind of analysis:

- **Is it the topic or the writing?** I tagged every post by theme and by caption type and compared groups with medians,
  spreads and sample sizes.
- **Is a pattern real, or did it just happen at the same time?** A regression adjusts each factor for the others, including
  page age.
- **Reach or conversation?** Replies and shares per 1,000 views, not just views.
- **Reliable or lucky?** Which themes perform consistently, not just occasionally.
- **How does the page develop over a longer period?** The pipeline stores the full post history and snapshots every post's
  metrics weekly.

So the two work together: **Insights for day-to-day monitoring, this project for a deeper look at what to change in my content
strategy.** Insights also covers things this project doesn't, such as where views come from and follower vs. non-follower reach.

## How it works

| Step | File | What it does |
|---|---|---|
| Extract | `threads_fetch.py` | Pulls posts and lifetime insights (views, likes, replies, reposts, quotes, shares), daily account views, weekly snapshots of every post and of followers, follower demographics and thumbnails of top posts |
| Enrich | `data/tags.csv`, `data/notes.json` | Manual labels per post (content theme and caption type, with written coding rules); test plan, hypotheses and English post descriptions |
| Analyse & publish | `build_dashboard.py` → `docs/index.html` | Medians with IQR and n, consistency vs. upside, engagement quality per 1,000 views, top-post cards (observed traits vs. hypothesis), a live regression summary and auto-detected caveats; self-contained Plotly dashboard |
| Model | `analysis/threads_regression.Rmd` | OLS on log(views) with robust (HC3) SEs, reported as % differences; robustness checks (median regression, without viral posts); Firth logistic regression for viral posts |
| Automate | `.github/workflows/refresh.yml` | GitHub Actions refreshes data and dashboard every Monday; GitHub Pages hosts it |

**Metric definitions.** Engagement = likes + replies + reposts + quotes + shares. Engagement rate = engagement ÷ views.
Viral tier = top 10% of this account's posts by views. Medians are used instead of means because views are heavily skewed.
Groups with fewer than 8 posts are flagged as low-confidence and not used for findings.

## Limitations
- **Observational data:** I chose what to post and when, so unobserved factors (photo quality, trends) can drive both content choice and reach.
- **Small sample:** 105 posts and 11 viral posts give wide confidence intervals, and the viral model is exploratory only.
- **Manual labels:** themes and caption types were coded by one person (me) who also knew the results; blind double-coding is planned.
- **Overlapping features:** emoji use and caption type move together, so their separate effects are hard to isolate.
- **Exposure time vs. page age:** with one measurement date the two are perfectly collinear. Older posts have had longer to collect
  views, which biases *against* higher reach for newer posts. Weekly post snapshots (from Dec 2026) will allow comparisons at a fixed post age.
- Follower history only starts with the first pipeline run (Dec 2026), because the API exposes the current count only.

## Run it yourself
```bash
pip install -r requirements.txt
export THREADS_ACCESS_TOKEN="..."   # long-lived Threads token; never commit it
python threads_fetch.py             # -> data/*.csv
python build_dashboard.py           # -> docs/index.html
```
Then knit `analysis/threads_regression.Rmd` in RStudio. To test without a token, run `python make_demo_data.py && python build_dashboard.py --data data_demo`. This uses simulated data, which the dashboard flags clearly.

**Tools:** Python (pandas, requests, statsmodels, Pillow) · R (tidyverse, sandwich, lmtest, logistf, quantreg) · Threads Graph API · Plotly.js · GitHub Actions · GitHub Pages
