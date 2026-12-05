# Token bucket rate limiting

The token bucket algorithm limits the average rate of requests while allowing short bursts.

## Algorithm

A bucket holds up to `capacity` tokens and is refilled at `rate` tokens per second. Each request removes one token (or a cost-weighted number); if the bucket is empty the request is rejected or delayed. Because the bucket can fill up while traffic is idle, a client may burst up to `capacity` requests at once and then continue at the refill rate.

## Lazy refill

Implementations do not run a timer per bucket. They store the token count and the timestamp of the last update, and on each request add `elapsed * rate` tokens, capped at capacity. In Redis the read-modify-write must be atomic, so it runs as a Lua script or uses a server-side function.

## Leaky bucket

The leaky bucket is the mirror image: requests enter a queue that drains at a constant rate, which smooths output but adds latency instead of allowing bursts. Generic cell rate algorithm (GCRA) is an equivalent formulation that stores a single theoretical arrival time per key. HTTP APIs usually answer a rejected request with status 429 Too Many Requests and a Retry-After header.
