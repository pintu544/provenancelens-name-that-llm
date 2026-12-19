# GRILL — ProvenanceLens for Kaggle "Name That LLM"
Q: Real competition data available? A: No — rules not yet accepted by Pintu (parent step). No download, no scraping. Build synthetic-only prep + swap-ready pipeline.
Q: What wins? Balanced accuracy across 18 classes, ~2,699 train passages / 150 prompts, ~4,000 hidden test, notebook ≤9h, no internet.
Q: Biggest trap? Prompt leakage: random CV overstates score when same prompt appears in train+valid. Must use group-by-prompt CV.
Q: Demo claim allowed? Only synthetic-archetype metrics, labelled SYNTHETIC everywhere. Never claim real model attribution accuracy.
Q: Audience? Provenance auditors / Kaggle competitors who need calibrated, explainable attribution + abstention, not a black-box guess.
