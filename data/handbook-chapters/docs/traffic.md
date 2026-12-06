# Rate limiting and caching

Shaping incoming traffic and serving hot data without overloading the origin.

## Token bucket rate limiting

The token bucket algorithm limits the average rate of requests while allowing short bursts.

### Algorithm

A bucket holds up to `capacity` tokens and is refilled at `rate` tokens per second. Each request removes one token (or a cost-weighted number); if the bucket is empty the request is rejected or delayed. Because the bucket can fill up while traffic is idle, a client may burst up to `capacity` requests at once and then continue at the refill rate.

### Lazy refill

Implementations do not run a timer per bucket. They store the token count and the timestamp of the last update, and on each request add `elapsed * rate` tokens, capped at capacity. In Redis the read-modify-write must be atomic, so it runs as a Lua script or uses a server-side function.

### Leaky bucket

The leaky bucket is the mirror image: requests enter a queue that drains at a constant rate, which smooths output but adds latency instead of allowing bursts. Generic cell rate algorithm (GCRA) is an equivalent formulation that stores a single theoretical arrival time per key. HTTP APIs usually answer a rejected request with status 429 Too Many Requests and a Retry-After header.

## Window-based rate limiting

Window algorithms count requests per key over a time window.

### Fixed window

A fixed window counter increments a key such as `user:42:2026-12-05T10:41` and rejects requests once the count exceeds the limit. It is cheap, one INCR with an expiry, but allows up to twice the limit around a boundary: a client can send the full limit at 10:41:59 and again at 10:42:00.

### Sliding window log

The sliding log stores the timestamp of every request in a sorted set and counts entries newer than now minus the window. It is exact, but memory grows with the limit, which makes it expensive for high limits.

### Sliding window counter

The sliding window counter approximates the log using only two fixed-window counters: the estimate is the current window's count plus the previous window's count weighted by the fraction of the previous window still inside the sliding window. Cloudflare reported an error of a fraction of a percent in production with this approximation. It is the usual choice for distributed limiters because it needs two keys per client.

### Distributed limits

With several gateway instances, counters live in a shared store such as Redis, or each instance enforces limit divided by the number of instances and accepts some inaccuracy.

## Caching strategies

Caching trades freshness for latency and load. The pattern decides who writes the cache and when.

### Cache-aside

The application reads from the cache and, on a miss, loads from the database and populates the cache. Writes go to the database and then delete the cache entry. Deleting rather than updating avoids racing writers leaving a stale value, though a read that started before the write can still repopulate an old value, so entries also need a TTL.

### Read-through and write-through

With read-through, the cache itself loads missing entries from the database. With write-through, every write goes to the cache and synchronously to the database, keeping them consistent at the cost of write latency. Write-behind (write-back) acknowledges after updating the cache and flushes to the database asynchronously, which is fast but can lose writes if the cache node fails.

### Invalidation

Time-based expiry is simple but serves stale data until the TTL passes. Event-driven invalidation subscribes to change events, for example from change data capture, and deletes affected keys. Versioned keys embed a version number so that a change simply makes old keys unreachable.

## Cache stampedes

A cache stampede, also called dog-piling, happens when a popular key expires and many concurrent requests miss at once, all recomputing the same value and hammering the database.

### Request coalescing

Only one request should recompute a missing value while others wait for its result. In a single process this is a per-key mutex or the singleflight pattern from Go. Across processes, a short-lived lock key in Redis set with NX and an expiry serves the same purpose; requests that fail to take the lock briefly serve a stale value or wait.

### Probabilistic early expiration

Instead of all requests seeing the expiry at the same instant, each request may decide to refresh early with a probability that rises as expiry approaches. The XFetch algorithm computes `now - delta * beta * ln(rand()) >= expiry`, where delta is the time the recomputation takes, so expensive values are refreshed earlier.

### Other mitigations

Add random jitter to TTLs so keys written together do not expire together. Keep serving the stale value while one background task refreshes it (stale-while-revalidate). Warm the cache before shifting traffic to a new cluster.

## Consistent hashing

Sharding keys with `hash(key) mod N` remaps almost every key when N changes. Consistent hashing remaps only about 1/N of the keys when a node joins or leaves.

### The ring

Nodes and keys are hashed onto the same circular space. A key belongs to the first node found clockwise from its position. When a node is added it takes over keys only from its clockwise neighbour.

### Virtual nodes

With few nodes the ring is unbalanced, so each physical node is placed at many points, often 100 to 200 virtual nodes. Virtual nodes also let a more powerful machine take a larger share by owning more points. Amazon's Dynamo and Apache Cassandra use this approach.

### Alternatives

Rendezvous hashing (highest random weight) scores every node for each key and picks the highest, needing no ring structure. Jump consistent hash maps keys to numbered buckets with no memory at all, but only supports adding or removing buckets at the end. Maglev hashing builds a lookup table that gives near-perfect balance for load balancers.
