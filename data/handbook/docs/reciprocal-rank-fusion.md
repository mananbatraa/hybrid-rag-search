# Reciprocal rank fusion

Reciprocal rank fusion (RRF) merges several ranked lists into one using only the ranks, not the scores.

## Formula

Each document receives the sum over the input lists of 1 / (k + rank), where rank starts at 1 and k is a constant, conventionally 60, from the original 2009 paper by Cormack, Clarke and Buettcher. A document ranked first by one retriever and absent from another still scores well, and documents found by several retrievers rise to the top.

## Why ranks instead of scores

Scores from different retrievers are not comparable: BM25 scores are unbounded and depend on the query, while cosine similarities sit in a narrow band. Combining raw scores requires normalization, such as min-max scaling, and per-dataset weight tuning. RRF needs none of that, which makes it a robust default for hybrid lexical and dense search.

## Reranking afterwards

Fusion only reorders candidates the first-stage retrievers found. A cross-encoder reranker can then read the query and each candidate passage together and rescore the top few dozen, which improves precision at the top of the list at the cost of extra latency.
