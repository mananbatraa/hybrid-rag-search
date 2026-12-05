# Bloom filters

A Bloom filter is a compact probabilistic set that answers "definitely not present" or "possibly present". It never gives false negatives but can give false positives.

## Structure

The filter is a bit array of m bits and k independent hash functions. Adding an element sets the k bits it hashes to. A lookup checks those k bits; if any is zero the element was never added. The false positive rate is approximately (1 - e^(-kn/m))^k for n inserted elements, and the optimal number of hash functions is k = (m/n) ln 2. Roughly 10 bits per element give a 1 percent false positive rate.

## Uses

LSM-tree storage engines such as RocksDB and Cassandra keep a Bloom filter per SSTable so a point lookup can skip files that cannot contain the key, avoiding disk reads. Web caches use them to avoid caching one-hit wonders, and databases use them in distributed joins.

## Limitations

Elements cannot be removed from a standard Bloom filter. Counting Bloom filters replace bits with small counters to allow deletion, and cuckoo filters support deletion with better space efficiency at low false positive rates.
