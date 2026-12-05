# Consistent hashing

Sharding keys with `hash(key) mod N` remaps almost every key when N changes. Consistent hashing remaps only about 1/N of the keys when a node joins or leaves.

## The ring

Nodes and keys are hashed onto the same circular space. A key belongs to the first node found clockwise from its position. When a node is added it takes over keys only from its clockwise neighbour.

## Virtual nodes

With few nodes the ring is unbalanced, so each physical node is placed at many points, often 100 to 200 virtual nodes. Virtual nodes also let a more powerful machine take a larger share by owning more points. Amazon's Dynamo and Apache Cassandra use this approach.

## Alternatives

Rendezvous hashing (highest random weight) scores every node for each key and picks the highest, needing no ring structure. Jump consistent hash maps keys to numbered buckets with no memory at all, but only supports adding or removing buckets at the end. Maglev hashing builds a lookup table that gives near-perfect balance for load balancers.
