# Exponential backoff with jitter

When a dependency fails, clients should retry, but immediate retries from many clients amplify the overload that caused the failure.

## Exponential backoff

Each retry waits longer than the last: base * 2^attempt, capped at a maximum such as 30 seconds. Retries also need a budget, either a maximum attempt count or a total deadline, and should only be applied to errors that are likely transient, such as timeouts, 429 and 503 responses.

## Why jitter matters

If thousands of clients fail at the same moment, plain exponential backoff makes them all retry at the same moments too, producing synchronized waves of traffic: a thundering herd. Adding randomness spreads retries out. With full jitter the sleep is a uniform random value between zero and the exponential delay; with equal jitter it is half the delay plus a random half. Simulations published by AWS show full jitter completes the work with the fewest total calls.

## Retry amplification

Retrying at every layer of a deep call graph multiplies attempts: three layers each retrying three times can turn one user request into 27 calls to the bottom service. Retry only at one layer, honour Retry-After headers, and combine retries with a circuit breaker.
