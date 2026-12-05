# Vector clocks

Physical clocks on different machines drift, so timestamps cannot reliably order events. Logical clocks capture causality instead.

## Lamport clocks

A Lamport clock is one counter per process, incremented on every event and set to max(local, received) + 1 on message receipt. If event a happened before b then L(a) < L(b), but the converse does not hold, so Lamport clocks cannot detect concurrency.

## Vector clocks

A vector clock keeps one counter per process. A process increments its own entry on each event and merges incoming vectors by taking the element-wise maximum. Event a happened before b exactly when a's vector is less than or equal to b's in every entry and strictly less in at least one. If neither dominates, the events are concurrent, which is how Dynamo-style stores detect conflicting writes to the same key and keep both versions as siblings.

## Practical concerns

Vectors grow with the number of writers, so systems prune old entries or use dotted version vectors keyed by replica rather than client. Hybrid logical clocks combine physical time with a logical counter to stay close to wall-clock time while preserving causality; CockroachDB uses them.
