"""Swap-ready, offline baseline for Kaggle Name That LLM. No data is included."""
from pathlib import Path
import sys

TRAIN = Path('/kaggle/input/competitions/name-that-llm/train.csv')
if not TRAIN.is_file():
    print('train.csv not found. Accept the competition rules, attach the competition dataset in Kaggle, then run this notebook.')
    raise SystemExit(0)

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

train = pd.read_csv(TRAIN)
# Competition schemas can change; set these names after inspecting the accepted data.
TEXT_COL = next((c for c in ('text', 'prompt_response', 'essay') if c in train.columns), None)
TARGET_COL = next((c for c in ('label', 'model', 'source') if c in train.columns), None)
GROUP_COL = 'prompt_id'
missing_config = [name for name, value in [('TEXT_COL', TEXT_COL), ('TARGET_COL', TARGET_COL)] if value is None]
if missing_config:
    raise ValueError(f'Update {", ".join(missing_config)} for columns: {list(train.columns)}')
if GROUP_COL not in train.columns:
    raise ValueError(
        f'Configured GROUP_COL={GROUP_COL!r} is missing. Inspect the accepted dataset schema '
        'and set GROUP_COL to its prompt grouping column; row-wise stratified CV is not used.'
    )

features = FeatureUnion([
    ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=250000, sublinear_tf=True)),
    ('char', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, max_features=400000, sublinear_tf=True)),
])
model = Pipeline([('tfidf', features), ('classifier', LogisticRegression(class_weight='balanced', max_iter=1200, solver='lbfgs', C=3.0))])
y = train[TARGET_COL].astype(str)
splitter = GroupKFold(n_splits=5)
splits = list(splitter.split(train[TEXT_COL], y, groups=train[GROUP_COL]))
scores = cross_val_score(model, train[TEXT_COL].fillna(''), y, cv=splits, scoring='balanced_accuracy', n_jobs=1)
print(f'CV balanced accuracy: {scores.mean():.4f} ± {scores.std():.4f}')
model.fit(train[TEXT_COL].fillna(''), y)

TEST = Path('/kaggle/input/competitions/name-that-llm/test.csv')
if not TEST.is_file():
    raise FileNotFoundError(f'Missing {TEST}; attach the competition test set.')
test = pd.read_csv(TEST)
if TEXT_COL not in test:
    raise ValueError(f'Test data must contain {TEXT_COL!r}')
predictions = model.predict(test[TEXT_COL].fillna(''))
# Confirm required ID and target names from the accepted competition rules before submission.
ID_COL = next((c for c in ('id', 'sample_id') if c in test.columns), None)
if ID_COL is None:
    raise ValueError(f'Update ID_COL for test columns: {list(test.columns)}')
submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET_COL: predictions})
submission.to_csv('submission.csv', index=False)
print('Wrote submission.csv; verify its schema against the accepted rules.')
