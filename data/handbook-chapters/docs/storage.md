# Storage engines

How databases lay data out on disk and keep it durable and readable under concurrent writes.

## Write-ahead logging and fsync

Write-ahead logging (WAL) is the rule that a change must be durably recorded in an append-only log before the data pages it modifies are written. After a crash the database replays the log to redo committed changes and undo uncommitted ones, as in the ARIES recovery algorithm.

### Durability needs fsync

A successful write() only places data in the operating system page cache. Data survives a power failure only after fsync() or fdatasync() returns. A commit is durable when the log record describing it has been fsynced. PostgreSQL controls this with the synchronous_commit setting; turning it off risks losing the last few hundred milliseconds of commits but never corrupts data.

### Group commit

fsync is slow, often a millisecond or more even on SSDs. Group commit batches the log records of many concurrent transactions into one fsync, multiplying throughput under load at the cost of a little latency.

### The fsyncgate lesson

In 2018 PostgreSQL developers found that on Linux a failed fsync could clear the error, so a retry would report success although data was lost. PostgreSQL now panics on fsync failure and recovers from the WAL. Directories must also be fsynced after creating or renaming files.

## B-trees

The B-tree, and in practice the B+ tree, is the classic on-disk index used by PostgreSQL, MySQL InnoDB and SQLite.

### Structure

Data is organized in fixed-size pages, typically 4 to 16 KB. Interior pages hold keys and child pointers; leaf pages hold the keys and either the rows or pointers to them, and leaves are linked for range scans. With a branching factor in the hundreds, a tree of depth four can index billions of rows, so a lookup touches only a few pages.

### Updates

Updates modify pages in place. Inserting into a full page splits it in two and inserts a separator key into the parent, which may split in turn. To survive a crash in the middle of a split, B-tree databases write changes to a write-ahead log before modifying pages.

### B-trees versus LSM trees

B-trees give predictable read latency and each key lives in exactly one place, which suits transactional locking. LSM trees sustain higher write throughput and compress better. B-trees suffer write amplification from rewriting whole pages for small changes, and fragmentation from page splits.

## Log-structured merge trees

An LSM tree turns random writes into sequential ones, which is why it is the storage engine behind LevelDB, RocksDB, Cassandra and ScyllaDB.

### Write path

A write is appended to a write-ahead log for durability and inserted into an in-memory sorted structure, the memtable. When the memtable is full it is frozen and flushed to disk as an immutable sorted file, an SSTable. Writes never modify files in place.

### Read path

A read checks the memtable, then SSTables from newest to oldest. Per-file Bloom filters and sparse indexes keep the number of disk reads low, but reads are still more expensive than in a B-tree.

### Compaction

Background compaction merges SSTables, discarding overwritten values and tombstones of deleted keys. Leveled compaction keeps each level about ten times larger than the previous one and bounds read amplification; size-tiered compaction merges files of similar size and has lower write amplification but needs more temporary space. The trade-off between read, write and space amplification is the central tuning problem of LSM engines.

## Bloom filters

A Bloom filter is a compact probabilistic set that answers "definitely not present" or "possibly present". It never gives false negatives but can give false positives.

### Structure

The filter is a bit array of m bits and k independent hash functions. Adding an element sets the k bits it hashes to. A lookup checks those k bits; if any is zero the element was never added. The false positive rate is approximately (1 - e^(-kn/m))^k for n inserted elements, and the optimal number of hash functions is k = (m/n) ln 2. Roughly 10 bits per element give a 1 percent false positive rate.

### Uses

LSM-tree storage engines such as RocksDB and Cassandra keep a Bloom filter per SSTable so a point lookup can skip files that cannot contain the key, avoiding disk reads. Web caches use them to avoid caching one-hit wonders, and databases use them in distributed joins.

### Limitations

Elements cannot be removed from a standard Bloom filter. Counting Bloom filters replace bits with small counters to allow deletion, and cuckoo filters support deletion with better space efficiency at low false positive rates.

## MVCC and snapshot isolation

Multi-version concurrency control lets readers and writers proceed without blocking each other by keeping several versions of each row.

### How versions work

Each row version records the transaction that created it and the one that deleted or replaced it. A transaction reads from a snapshot: it sees only versions committed before the snapshot was taken. In PostgreSQL these are the xmin and xmax system columns, and an update writes a new tuple rather than changing the old one in place.

### Snapshot isolation

Under snapshot isolation every transaction reads from one consistent snapshot, and a write conflicts if another concurrent transaction already committed a change to the same row (first committer wins). PostgreSQL's REPEATABLE READ level is snapshot isolation.

### Garbage collection

Old versions must be removed once no snapshot can see them. PostgreSQL does this with VACUUM; a long-running transaction keeps old versions alive and causes table bloat. Transaction ID wraparound is another reason VACUUM must run regularly. MySQL InnoDB keeps old versions in undo logs instead and purges them in the background.
