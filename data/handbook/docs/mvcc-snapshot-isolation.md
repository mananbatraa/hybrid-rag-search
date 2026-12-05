# MVCC and snapshot isolation

Multi-version concurrency control lets readers and writers proceed without blocking each other by keeping several versions of each row.

## How versions work

Each row version records the transaction that created it and the one that deleted or replaced it. A transaction reads from a snapshot: it sees only versions committed before the snapshot was taken. In PostgreSQL these are the xmin and xmax system columns, and an update writes a new tuple rather than changing the old one in place.

## Snapshot isolation

Under snapshot isolation every transaction reads from one consistent snapshot, and a write conflicts if another concurrent transaction already committed a change to the same row (first committer wins). PostgreSQL's REPEATABLE READ level is snapshot isolation.

## Garbage collection

Old versions must be removed once no snapshot can see them. PostgreSQL does this with VACUUM; a long-running transaction keeps old versions alive and causes table bloat. Transaction ID wraparound is another reason VACUUM must run regularly. MySQL InnoDB keeps old versions in undo logs instead and purges them in the background.
