# Cross-encoder reranking

Dense retrievers are bi-encoders: the query and the document are embedded separately and compared with a dot product, which lets document vectors be computed ahead of time. A cross-encoder instead feeds the query and the document together through a transformer and outputs one relevance score.

## Why it is more accurate

Because every query token can attend to every document token, a cross-encoder captures exact interactions such as negation, which entity a number refers to, or whether the passage actually answers the question. On benchmarks such as MS MARCO, reranking BM25 candidates with a cross-encoder substantially improves MRR@10.

## Cost

Nothing can be precomputed, so the model runs once per query-document pair at query time. A small model such as MiniLM-L6 scores about a hundred pairs in tens of milliseconds on a CPU, so rerankers are applied only to the top 20 to 100 candidates from a fast first stage. This retrieve-then-rerank pipeline is the standard architecture for high-quality search.

## Choosing candidates

The reranker cannot recover a relevant document the first stage missed, so first-stage recall at the candidate depth bounds final quality. Hybrid retrieval raises that recall ceiling.
