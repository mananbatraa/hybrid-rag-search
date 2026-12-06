# Search and retrieval

Building blocks of a hybrid retrieval system, from lexical scoring to reranking.

## BM25 ranking

BM25 is the standard lexical ranking function in search engines such as Lucene, Elasticsearch and OpenSearch.

### Formula

For each query term, BM25 multiplies the inverse document frequency by a saturating function of the term frequency in the document: idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avglen)). The parameter k1, usually 1.2 to 2.0, controls how quickly repeated occurrences stop adding score. The parameter b, usually 0.75, controls length normalization so that long documents are not favoured just for containing more words.

### Compared with TF-IDF

Classic TF-IDF grows linearly with term frequency. BM25's saturation and length normalization make it much more robust, which is why it remains a strong baseline that neural retrievers must beat.

### Strengths and weaknesses

BM25 excels at exact matches: product codes, error messages, function names and rare terms. It fails on vocabulary mismatch, when the query and document use different words for the same idea, such as "car" and "automobile". Hybrid search combines BM25 with dense embeddings to get both, often with reciprocal rank fusion.

## HNSW vector indexes

Hierarchical navigable small world graphs are the most widely used index for approximate nearest neighbour search over embeddings, used by Qdrant, Weaviate, pgvector, Lucene and FAISS.

### Structure

HNSW builds a multi-layer proximity graph. Every vector is in the bottom layer, and each vector is promoted to higher layers with exponentially decreasing probability, much like a skip list. A search enters at the top layer, greedily moves to the neighbour closest to the query, and descends layer by layer, refining the candidate set at the bottom.

### Parameters

M is the number of neighbours each node keeps; higher M improves recall and costs memory. ef_construction controls how many candidates are considered while building the graph. ef_search, set per query, trades recall for latency: a larger beam explores more of the graph.

### Trade-offs

HNSW gives high recall at low latency but keeps the graph in memory and is slower to build than inverted-file (IVF) indexes. Deletes are usually handled with tombstones. Filtering by metadata during search can break graph connectivity, so engines such as Qdrant add extra links for filtered search. Product quantization compresses vectors to reduce memory at some cost in accuracy.

## Reciprocal rank fusion

Reciprocal rank fusion (RRF) merges several ranked lists into one using only the ranks, not the scores.

### Formula

Each document receives the sum over the input lists of 1 / (k + rank), where rank starts at 1 and k is a constant, conventionally 60, from the original 2009 paper by Cormack, Clarke and Buettcher. A document ranked first by one retriever and absent from another still scores well, and documents found by several retrievers rise to the top.

### Why ranks instead of scores

Scores from different retrievers are not comparable: BM25 scores are unbounded and depend on the query, while cosine similarities sit in a narrow band. Combining raw scores requires normalization, such as min-max scaling, and per-dataset weight tuning. RRF needs none of that, which makes it a robust default for hybrid lexical and dense search.

### Reranking afterwards

Fusion only reorders candidates the first-stage retrievers found. A cross-encoder reranker can then read the query and each candidate passage together and rescore the top few dozen, which improves precision at the top of the list at the cost of extra latency.

## Cross-encoder reranking

Dense retrievers are bi-encoders: the query and the document are embedded separately and compared with a dot product, which lets document vectors be computed ahead of time. A cross-encoder instead feeds the query and the document together through a transformer and outputs one relevance score.

### Why it is more accurate

Because every query token can attend to every document token, a cross-encoder captures exact interactions such as negation, which entity a number refers to, or whether the passage actually answers the question. On benchmarks such as MS MARCO, reranking BM25 candidates with a cross-encoder substantially improves MRR@10.

### Cost

Nothing can be precomputed, so the model runs once per query-document pair at query time. A small model such as MiniLM-L6 scores about a hundred pairs in tens of milliseconds on a CPU, so rerankers are applied only to the top 20 to 100 candidates from a fast first stage. This retrieve-then-rerank pipeline is the standard architecture for high-quality search.

### Choosing candidates

The reranker cannot recover a relevant document the first stage missed, so first-stage recall at the candidate depth bounds final quality. Hybrid retrieval raises that recall ceiling.

## Chunking documents for retrieval

Retrieval-augmented generation splits documents into chunks before indexing, because embedding models have input limits and because the language model should receive only the relevant passages.

### Fixed-size chunks

The simplest approach splits every N tokens with some overlap, for example 256 tokens with a 32-token overlap. It is predictable but cuts sentences and tables in half, and a chunk can lose the context of the section it came from.

### Structure-aware chunks

Splitting on document structure, such as Markdown headings, paragraphs and sentences, keeps coherent units together. Prepending the document title and heading path, for example "Handbook > Caching > Invalidation", to each chunk restores context that a chunk lacks on its own and noticeably improves retrieval for short chunks.

### Choosing a size

Small chunks match narrow questions precisely but fragment explanations; large chunks carry more context but dilute the embedding with unrelated content and waste the model's context window. Sizes between 100 and 400 words are common. The right answer depends on the corpus and the questions, so measure recall and nDCG on labeled queries instead of guessing.
