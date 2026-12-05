# Circuit breakers

A circuit breaker stops a service from repeatedly calling a dependency that is failing, giving the dependency time to recover and failing fast for callers.

## States

In the closed state calls pass through and failures are counted in a rolling window. When the failure rate crosses a threshold, for example 50 percent of at least 20 calls, the breaker opens and calls fail immediately without touching the network. After a cool-down period it moves to half-open and lets a few trial requests through; success closes the breaker, failure opens it again.

## Design choices

Count slow calls as failures, because a dependency that answers in 30 seconds is as harmful as one that errors. Keep a separate breaker per downstream host or endpoint so one bad replica does not cut off healthy ones. Pair the breaker with a fallback, such as a cached value or a degraded response, and expose its state as a metric.

## Related patterns

Bulkheads isolate resources, for example a dedicated connection pool per dependency, so one slow dependency cannot exhaust every thread. Timeouts bound each call. Load shedding rejects work at the server when it is already saturated.
