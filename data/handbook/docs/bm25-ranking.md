# BM25 ranking

BM25 is the standard lexical ranking function in search engines such as Lucene, Elasticsearch and OpenSearch.

## Formula

For each query term, BM25 multiplies the inverse document frequency by a saturating function of the term frequency in the document: idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avglen)). The parameter k1, usually 1.2 to 2.0, controls how quickly repeated occurrences stop adding score. The parameter b, usually 0.75, controls length normalization so that long documents are not favoured just for containing more words.

## Compared with TF-IDF

Classic TF-IDF grows linearly with term frequency. BM25's saturation and length normalization make it much more robust, which is why it remains a strong baseline that neural retrievers must beat.

## Strengths and weaknesses

BM25 excels at exact matches: product codes, error messages, function names and rare terms. It fails on vocabulary mismatch, when the query and document use different words for the same idea, such as "car" and "automobile". Hybrid search combines BM25 with dense embeddings to get both, often with reciprocal rank fusion.
