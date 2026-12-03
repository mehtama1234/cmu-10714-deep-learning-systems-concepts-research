# CMU 10-414/714: Deep Learning Systems (Fall 2026)

Source-pinned first-principles research lab for **CMU 10-414/714: Deep Learning Systems** (Tianqi Chen, Tim Dettmers, Zico Kolter).

- Official course site: https://dlsyscourse.org/
- Working standard: [`AGENTS.md`](AGENTS.md)

## Quick Verification

```bash
python3 scripts/why_ladder.py validate-all analysis/why-ladder
python3 experiments/run_all.py
python3 scripts/build_site.py
python3 scripts/verify_site.py
```

## Website

`site/index.html` is the course's start page, built from the signal-desk-ui kit: one page for each unit, a sources page
with every number, its source and where in it, and the kit's own CSS, one script and fonts in `site/sd-kit/`. It makes
no network request. The older pages stay in `site/`; the start page lists `earlier-index.html` and the pages its menu links to under "Earlier notes".

To rebuild it, with a signal-desk-ui checkout beside this one (run `npm ci` there once):

```bash
scripts/build_site_from_kit.sh ../signal-desk-ui
```

Open `site/index.html` in a browser; the folder also works from any static host. `site/site.json` records the kit
commit and the export date.
