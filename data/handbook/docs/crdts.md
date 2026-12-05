# CRDTs

Conflict-free replicated data types are data structures that replicas can update independently and merge automatically, always converging to the same state without coordination.

## Two families

State-based CRDTs send their whole state and merge with a function that is commutative, associative and idempotent, a join on a semilattice. Operation-based CRDTs broadcast operations, which must commute and be delivered exactly once in causal order.

## Examples

- G-Counter: one counter per replica, value is the sum, merge takes the per-replica maximum.
- PN-Counter: two G-Counters, one for increments and one for decrements.
- LWW-Register: keeps the value with the highest timestamp; ties broken by replica id.
- OR-Set (observed-remove set): tags each add with a unique id so that a concurrent add and remove resolve in favour of the add.
- Sequence CRDTs such as RGA and the structures in Yjs and Automerge support collaborative text editing.

## Trade-offs

CRDTs give availability during partitions and offline editing, which suits local-first applications. They cannot enforce global invariants such as "balance never below zero", and metadata such as tombstones can grow large without garbage collection.
