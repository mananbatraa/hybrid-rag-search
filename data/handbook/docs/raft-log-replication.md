# Raft log replication

Once elected, the leader accepts client commands, appends them to its log and replicates them to followers with AppendEntries RPCs.

## Consistency check

Each AppendEntries request carries the index and term of the entry immediately preceding the new ones (prevLogIndex and prevLogTerm). A follower rejects the request if its log has no matching entry there. The leader then decrements nextIndex for that follower and retries until the logs agree, after which conflicting follower entries are overwritten. An optimization returns the conflicting term and its first index so the leader can skip a whole term per round trip.

## Commitment

An entry is committed once the leader has stored it on a majority of servers. The leader only counts replicas for entries from its own current term; earlier-term entries become committed indirectly. Committed entries are applied to the state machine in log order, and the leader advertises its commit index in later heartbeats so followers apply them too.

## Linearizable reads

Serving reads from the leader's state machine is not enough, because a deposed leader may not know it lost leadership. The ReadIndex protocol records the commit index, confirms leadership with a round of heartbeats to a majority, and answers once the state machine has applied up to that index. Lease-based reads skip the heartbeat round but depend on bounded clock drift.
