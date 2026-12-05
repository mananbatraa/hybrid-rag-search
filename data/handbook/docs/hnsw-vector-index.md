# HNSW vector indexes

Hierarchical navigable small world graphs are the most widely used index for approximate nearest neighbour search over embeddings, used by Qdrant, Weaviate, pgvector, Lucene and FAISS.

## Structure

HNSW builds a multi-layer proximity graph. Every vector is in the bottom layer, and each vector is promoted to higher layers with exponentially decreasing probability, much like a skip list. A search enters at the top layer, greedily moves to the neighbour closest to the query, and descends layer by layer, refining the candidate set at the bottom.

## Parameters

M is the number of neighbours each node keeps; higher M improves recall and costs memory. ef_construction controls how many candidates are considered while building the graph. ef_search, set per query, trades recall for latency: a larger beam explores more of the graph.

## Trade-offs

HNSW gives high recall at low latency but keeps the graph in memory and is slower to build than inverted-file (IVF) indexes. Deletes are usually handled with tombstones. Filtering by metadata during search can break graph connectivity, so engines such as Qdrant add extra links for filtered search. Product quantization compresses vectors to reduce memory at some cost in accuracy.
