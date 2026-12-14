# TP14 data sources

## Sentiment

`sentiment.csv` contains real review sentences from the UCI **Sentiment Labelled
Sentences** dataset: Amazon products, IMDb movies, and Yelp restaurants.
The label is 0 for negative and 1 for positive sentiment.

- Source: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
- Download: https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip
- Citation: Kotzias, D. (2015). *Sentiment Labelled Sentences*. UCI Machine
  Learning Repository. https://doi.org/10.24432/C57604
- Paper: Kotzias, D., Denil, M., de Freitas, N., and Smyth, P. (2015).
  *From Group to Individual Labels Using Deep Features*. KDD.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Whitespace is normalized before exact deduplication across all three domains.
The first source record is retained for duplicates with matching labels.
Every member of a label-conflicting group would be removed; none occurred.
Splits are 60% train, 20% validation, and 20% test, stratified jointly by domain
and label using seed 411. Rounding produces the counts recorded in `sources.json`.
These are teaching splits, not official benchmark splits. The original archive
orders records by source; IDs retain the original source and zero-based line index.
No sentences were paraphrased and no labels were inferred or generated.

## Science passage retrieval

`corpus.jsonl` and `queries.jsonl` contain 120 original supporting passages and
associated questions from the **SciQ validation split**. Each query has one
recorded relevant document: the support supplied with that original question.
Other passages may also be relevant; the recorded relevance is not exhaustive.

- Source: https://huggingface.co/datasets/allenai/sciq
- Original download: https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip
- Paper: Welbl, J., Liu, N. F., and Gardner, M. (2017). *Crowdsourcing Multiple
  Choice Science Questions*. Proceedings of the Third Workshop on Noisy
  User-generated Text. https://aclanthology.org/W17-4413/
- License: [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/).

Selection uses seed 411 and samples 120 nonempty, distinct original support
passages without replacement. The first 20 sampled questions are marked
`exploration`; the remaining 100 are marked `evaluation`. Corpus order is by
source ID, independently of query order. No choice depends on a model's scores.
Questions and support passages are copied without paraphrasing; surrounding
whitespace is removed. Source indices are zero-based within `valid.json` in the
original archive, labelled `validation` here. This is a teaching retrieval task
constructed from SciQ, not the official SciQ multiple-choice benchmark.

Some science questions omit qualifying context or simplify the underlying
science. The exercise evaluates retrieval of the annotated source passage.

## Reproducibility and notices

`sources.json` records original archive checksums, selection rules, row counts,
removed record IDs, and selected original SciQ indices. Original source notices
are retained in `source_notices/`; they are archival copies and may contain old
URLs. The current source links above are the links used by the practical.
