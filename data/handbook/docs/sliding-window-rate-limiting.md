# Window-based rate limiting

Window algorithms count requests per key over a time window.

## Fixed window

A fixed window counter increments a key such as `user:42:2026-12-05T10:41` and rejects requests once the count exceeds the limit. It is cheap, one INCR with an expiry, but allows up to twice the limit around a boundary: a client can send the full limit at 10:41:59 and again at 10:42:00.

## Sliding window log

The sliding log stores the timestamp of every request in a sorted set and counts entries newer than now minus the window. It is exact, but memory grows with the limit, which makes it expensive for high limits.

## Sliding window counter

The sliding window counter approximates the log using only two fixed-window counters: the estimate is the current window's count plus the previous window's count weighted by the fraction of the previous window still inside the sliding window. Cloudflare reported an error of a fraction of a percent in production with this approximation. It is the usual choice for distributed limiters because it needs two keys per client.

## Distributed limits

With several gateway instances, counters live in a shared store such as Redis, or each instance enforces limit divided by the number of instances and accepts some inaccuracy.
