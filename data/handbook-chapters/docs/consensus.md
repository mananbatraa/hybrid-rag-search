# Consensus and replication

How replicas agree on an ordered log, and how they reconcile when they cannot coordinate.

## Raft leader election

Raft keeps a replicated log consistent by electing a single leader per term. Every node starts as a follower and waits for heartbeats from a leader.

### Election timeouts

If a follower hears nothing for its election timeout it becomes a candidate, increments its current term, votes for itself and sends RequestVote RPCs to every peer. Timeouts are randomized, typically between 150 and 300 milliseconds, so that two followers rarely time out together and split the vote. A candidate wins when it collects votes from a majority of the cluster; it then sends empty AppendEntries heartbeats to assert leadership.

### Voting rules

A node grants at most one vote per term, on a first-come basis. It refuses to vote for a candidate whose log is less up to date than its own, comparing the term of the last entry first and the log length second. This election restriction guarantees that every elected leader already holds all committed entries.

### Pre-vote and check-quorum

A node that was partitioned away keeps incrementing its term and, when it rejoins, forces a needless election. The pre-vote extension makes a would-be candidate first ask whether peers would vote for it, without changing any term. Check-quorum makes a leader step down when it has not heard from a majority within an election timeout, so a minority leader cannot keep serving stale reads.

## Raft log replication

Once elected, the leader accepts client commands, appends them to its log and replicates them to followers with AppendEntries RPCs.

### Consistency check

Each AppendEntries request carries the index and term of the entry immediately preceding the new ones (prevLogIndex and prevLogTerm). A follower rejects the request if its log has no matching entry there. The leader then decrements nextIndex for that follower and retries until the logs agree, after which conflicting follower entries are overwritten. An optimization returns the conflicting term and its first index so the leader can skip a whole term per round trip.

### Commitment

An entry is committed once the leader has stored it on a majority of servers. The leader only counts replicas for entries from its own current term; earlier-term entries become committed indirectly. Committed entries are applied to the state machine in log order, and the leader advertises its commit index in later heartbeats so followers apply them too.

### Linearizable reads

Serving reads from the leader's state machine is not enough, because a deposed leader may not know it lost leadership. The ReadIndex protocol records the commit index, confirms leadership with a round of heartbeats to a majority, and answers once the state machine has applied up to that index. Lease-based reads skip the heartbeat round but depend on bounded clock drift.

## Raft snapshots and log compaction

A Raft log grows without bound, so servers periodically compact it. Each server independently writes a snapshot of its state machine and discards the log prefix the snapshot covers.

### What a snapshot contains

The snapshot stores the serialized state machine plus the index and term of the last entry it includes (lastIncludedIndex and lastIncludedTerm). Those two values let the AppendEntries consistency check still work for the first entry after the snapshot. Cluster membership as of that index must be saved too.

### InstallSnapshot

When a follower lags so far behind that the leader has already discarded the entries it needs, the leader sends its snapshot with the InstallSnapshot RPC instead. Large snapshots are sent in chunks with an offset, and the follower replaces its state machine only after the final chunk arrives. If the follower's log contains entries past the snapshot that match, it keeps them; otherwise it discards the whole log.

### When to snapshot

A common policy snapshots when the log exceeds a fixed size, for example 64 MB. Writing a snapshot must not block the apply loop for long, so implementations take a copy-on-write image or fork the process, as Redis does for RDB persistence.

## Paxos in brief

Paxos, introduced by Leslie Lamport, lets a set of acceptors agree on a single value even when messages are lost or delayed and nodes crash and recover.

### Two phases

In phase 1 a proposer picks a ballot number and sends Prepare messages. Each acceptor promises to ignore lower ballots and reports the highest-numbered proposal it has already accepted. In phase 2, if a majority promised, the proposer sends Accept with the value from the highest reported proposal, or its own value if none was reported. A value is chosen once a majority accepts it.

### Multi-Paxos

Running both phases for every log slot is expensive. Multi-Paxos elects a distinguished proposer that runs phase 1 once for all future slots and then needs only phase 2 per command, which is essentially what Raft's leader does. Raft was designed to be easier to understand than Multi-Paxos and fixes details Paxos leaves open, such as how leaders are chosen and how logs are repaired.

### Liveness

Two proposers can keep pre-empting each other with ever higher ballots, so Paxos alone guarantees safety but not progress. Practical systems add a leader election with randomized backoff.

## Vector clocks

Physical clocks on different machines drift, so timestamps cannot reliably order events. Logical clocks capture causality instead.

### Lamport clocks

A Lamport clock is one counter per process, incremented on every event and set to max(local, received) + 1 on message receipt. If event a happened before b then L(a) < L(b), but the converse does not hold, so Lamport clocks cannot detect concurrency.

### Vector clocks

A vector clock keeps one counter per process. A process increments its own entry on each event and merges incoming vectors by taking the element-wise maximum. Event a happened before b exactly when a's vector is less than or equal to b's in every entry and strictly less in at least one. If neither dominates, the events are concurrent, which is how Dynamo-style stores detect conflicting writes to the same key and keep both versions as siblings.

### Practical concerns

Vectors grow with the number of writers, so systems prune old entries or use dotted version vectors keyed by replica rather than client. Hybrid logical clocks combine physical time with a logical counter to stay close to wall-clock time while preserving causality; CockroachDB uses them.

## CRDTs

Conflict-free replicated data types are data structures that replicas can update independently and merge automatically, always converging to the same state without coordination.

### Two families

State-based CRDTs send their whole state and merge with a function that is commutative, associative and idempotent, a join on a semilattice. Operation-based CRDTs broadcast operations, which must commute and be delivered exactly once in causal order.

### Examples

- G-Counter: one counter per replica, value is the sum, merge takes the per-replica maximum.
- PN-Counter: two G-Counters, one for increments and one for decrements.
- LWW-Register: keeps the value with the highest timestamp; ties broken by replica id.
- OR-Set (observed-remove set): tags each add with a unique id so that a concurrent add and remove resolve in favour of the add.
- Sequence CRDTs such as RGA and the structures in Yjs and Automerge support collaborative text editing.

### Trade-offs

CRDTs give availability during partitions and offline editing, which suits local-first applications. They cannot enforce global invariants such as "balance never below zero", and metadata such as tombstones can grow large without garbage collection.
