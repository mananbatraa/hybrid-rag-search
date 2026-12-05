# Write-ahead logging and fsync

Write-ahead logging (WAL) is the rule that a change must be durably recorded in an append-only log before the data pages it modifies are written. After a crash the database replays the log to redo committed changes and undo uncommitted ones, as in the ARIES recovery algorithm.

## Durability needs fsync

A successful write() only places data in the operating system page cache. Data survives a power failure only after fsync() or fdatasync() returns. A commit is durable when the log record describing it has been fsynced. PostgreSQL controls this with the synchronous_commit setting; turning it off risks losing the last few hundred milliseconds of commits but never corrupts data.

## Group commit

fsync is slow, often a millisecond or more even on SSDs. Group commit batches the log records of many concurrent transactions into one fsync, multiplying throughput under load at the cost of a little latency.

## The fsyncgate lesson

In 2018 PostgreSQL developers found that on Linux a failed fsync could clear the error, so a retry would report success although data was lost. PostgreSQL now panics on fsync failure and recovers from the WAL. Directories must also be fsynced after creating or renaming files.
