# Chunking documents for retrieval

Retrieval-augmented generation splits documents into chunks before indexing, because embedding models have input limits and because the language model should receive only the relevant passages.

## Fixed-size chunks

The simplest approach splits every N tokens with some overlap, for example 256 tokens with a 32-token overlap. It is predictable but cuts sentences and tables in half, and a chunk can lose the context of the section it came from.

## Structure-aware chunks

Splitting on document structure, such as Markdown headings, paragraphs and sentences, keeps coherent units together. Prepending the document title and heading path, for example "Handbook > Caching > Invalidation", to each chunk restores context that a chunk lacks on its own and noticeably improves retrieval for short chunks.

## Choosing a size

Small chunks match narrow questions precisely but fragment explanations; large chunks carry more context but dilute the embedding with unrelated content and waste the model's context window. Sizes between 100 and 400 words are common. The right answer depends on the corpus and the questions, so measure recall and nDCG on labeled queries instead of guessing.
