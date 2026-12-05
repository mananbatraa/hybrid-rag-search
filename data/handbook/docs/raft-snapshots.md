# Raft snapshots and log compaction

A Raft log grows without bound, so servers periodically compact it. Each server independently writes a snapshot of its state machine and discards the log prefix the snapshot covers.

## What a snapshot contains

The snapshot stores the serialized state machine plus the index and term of the last entry it includes (lastIncludedIndex and lastIncludedTerm). Those two values let the AppendEntries consistency check still work for the first entry after the snapshot. Cluster membership as of that index must be saved too.

## InstallSnapshot

When a follower lags so far behind that the leader has already discarded the entries it needs, the leader sends its snapshot with the InstallSnapshot RPC instead. Large snapshots are sent in chunks with an offset, and the follower replaces its state machine only after the final chunk arrives. If the follower's log contains entries past the snapshot that match, it keeps them; otherwise it discards the whole log.

## When to snapshot

A common policy snapshots when the log exceeds a fixed size, for example 64 MB. Writing a snapshot must not block the apply loop for long, so implementations take a copy-on-write image or fork the process, as Redis does for RDB persistence.
