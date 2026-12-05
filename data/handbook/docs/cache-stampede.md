# Cache stampedes

A cache stampede, also called dog-piling, happens when a popular key expires and many concurrent requests miss at once, all recomputing the same value and hammering the database.

## Request coalescing

Only one request should recompute a missing value while others wait for its result. In a single process this is a per-key mutex or the singleflight pattern from Go. Across processes, a short-lived lock key in Redis set with NX and an expiry serves the same purpose; requests that fail to take the lock briefly serve a stale value or wait.

## Probabilistic early expiration

Instead of all requests seeing the expiry at the same instant, each request may decide to refresh early with a probability that rises as expiry approaches. The XFetch algorithm computes `now - delta * beta * ln(rand()) >= expiry`, where delta is the time the recomputation takes, so expensive values are refreshed earlier.

## Other mitigations

Add random jitter to TTLs so keys written together do not expire together. Keep serving the stale value while one background task refreshes it (stale-while-revalidate). Warm the cache before shifting traffic to a new cluster.
