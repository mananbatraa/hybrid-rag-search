# Log-structured merge trees

An LSM tree turns random writes into sequential ones, which is why it is the storage engine behind LevelDB, RocksDB, Cassandra and ScyllaDB.

## Write path

A write is appended to a write-ahead log for durability and inserted into an in-memory sorted structure, the memtable. When the memtable is full it is frozen and flushed to disk as an immutable sorted file, an SSTable. Writes never modify files in place.

## Read path

A read checks the memtable, then SSTables from newest to oldest. Per-file Bloom filters and sparse indexes keep the number of disk reads low, but reads are still more expensive than in a B-tree.

## Compaction

Background compaction merges SSTables, discarding overwritten values and tombstones of deleted keys. Leveled compaction keeps each level about ten times larger than the previous one and bounds read amplification; size-tiered compaction merges files of similar size and has lower write amplification but needs more temporary space. The trade-off between read, write and space amplification is the central tuning problem of LSM engines.
