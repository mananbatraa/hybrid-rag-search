# B-trees

The B-tree, and in practice the B+ tree, is the classic on-disk index used by PostgreSQL, MySQL InnoDB and SQLite.

## Structure

Data is organized in fixed-size pages, typically 4 to 16 KB. Interior pages hold keys and child pointers; leaf pages hold the keys and either the rows or pointers to them, and leaves are linked for range scans. With a branching factor in the hundreds, a tree of depth four can index billions of rows, so a lookup touches only a few pages.

## Updates

Updates modify pages in place. Inserting into a full page splits it in two and inserts a separator key into the parent, which may split in turn. To survive a crash in the middle of a split, B-tree databases write changes to a write-ahead log before modifying pages.

## B-trees versus LSM trees

B-trees give predictable read latency and each key lives in exactly one place, which suits transactional locking. LSM trees sustain higher write throughput and compress better. B-trees suffer write amplification from rewriting whole pages for small changes, and fragmentation from page splits.
