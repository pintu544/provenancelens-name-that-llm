# ProvenanceLens

**Live demo:** https://provenancelens-name-that-llm.vercel.app

A browser-only stylometry demo inspired by the Kaggle **Name That LLM** event. The interactive classifier compares text with six invented style archetypes. Each archetype has hand-set feature targets; deterministic jitter around those targets produces the centroids used for comparison. It does not train on passages. The fixed-passage synthetic self-check measures only whether a few bundled example passages resemble their hand-set synthetic labels. Neither scores nor the self-check measure attribution accuracy on real models or competition data.

## Event facts in the supplied project brief

The brief describes an 18-class balanced-accuracy competition, with entry closing 6 January 2027 at 23:59 UTC and final submission closing 13 January 2027 at 23:59 UTC. It lists $50,000 in awards, a nine-hour notebook limit, and no internet access during notebook execution. These dates and terms are copied from the project brief and are not independently verified here; check the accepted competition rules for current authoritative terms.

## Run locally

Serve this folder over HTTP. Do not open `index.html` through `file://`; the app's JavaScript module imports require an HTTP origin.

```sh
python3 -m http.server
```

Then open <http://localhost:8000> in a modern browser. No install, build, or network access is required by the app.

Run the test suite with:

```sh
node --test
```

## Real data boundary

No competition data is bundled, downloaded, or scraped. The Kaggle pipeline at `notebook/name-that-llm-pipeline.py` reads `/kaggle/input/competitions/name-that-llm/train.csv` only when it exists. Otherwise it prints setup instructions and exits successfully. After accepting the competition rules, attach the official dataset in Kaggle, inspect its schema, and update `TEXT_COL`, `TARGET_COL`, and `GROUP_COL` to match the provided files. The pipeline requires a configured prompt grouping column and stops with an error if that column is missing; it never silently switches to row-wise stratified folds. Confirm all preprocessing and model choices comply with the accepted rules before submission.

The web demo must continue to label synthetic classifier results and metrics. It is not a real model detector and should not be used as evidence of authorship.
