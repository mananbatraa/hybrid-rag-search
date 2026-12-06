# Messaging and resilience

Consuming streams safely and keeping a system healthy when dependencies slow down or fail.

## Kafka consumer groups and offsets

Kafka scales consumption by splitting a topic into partitions and assigning each partition to exactly one consumer within a consumer group.

### Partitions and ordering

Messages with the same key go to the same partition, and order is guaranteed only within a partition. The number of partitions caps the parallelism of a group: extra consumers beyond the partition count sit idle.

### Offsets and delivery semantics

Each group commits the offset of the next message to read per partition. Committing after processing gives at-least-once delivery, since a crash before the commit replays messages. Committing before processing gives at-most-once. Exactly-once processing within Kafka uses idempotent producers and transactions that commit offsets and output atomically.

### Rebalancing

When a consumer joins, leaves or stops polling, the group rebalances partitions. If processing a batch takes longer than `max.poll.interval.ms` (five minutes by default), the consumer is considered dead and its partitions are reassigned, which commonly causes duplicate processing. Cooperative incremental rebalancing moves only the partitions that need to move instead of stopping the whole group. Consumer lag, the difference between the latest offset and the committed offset, is the key health metric.

## Dead-letter queues

A dead-letter queue (DLQ) holds messages that could not be processed after repeated attempts, so one bad message does not block a partition or spin forever.

### When to dead-letter

Distinguish transient failures, such as a timeout from a downstream service, from permanent ones, such as a message that fails schema validation. Transient failures get retries with exponential backoff; permanent failures, and transient ones that exhaust the retry budget, go to the DLQ immediately. A message that keeps crashing the consumer is called a poison message.

### What to store

Keep the original payload unchanged together with headers describing the failure: the error, the number of attempts, the original topic and partition, and timestamps. Without this context operators cannot decide whether to replay or discard.

### Replay

A DLQ needs tooling: inspect messages, fix the bug, then replay them to the original topic. Replayed messages must be processed idempotently, because some may have partly succeeded the first time. Alert on DLQ depth and age; a DLQ nobody watches is just a slower way to lose data.

## Backpressure

Backpressure is how a slow consumer signals a fast producer to slow down, instead of letting queues grow until memory runs out.

### Bounded queues

Every queue between stages should be bounded. When it is full the producer must block, drop work, or fail fast. Unbounded queues hide overload: latency grows with queue length while throughput stays flat, and the process eventually crashes. Little's law, L = λW, relates the number of items in a system to arrival rate and time in system, which shows how quickly latency grows as a queue fills.

### Mechanisms

TCP flow control applies backpressure with the receive window. Reactive Streams has subscribers request n items at a time. Go channels block a sender when the buffer is full. At a service boundary, return 503 or 429 so clients back off, and shed load by rejecting the lowest-priority requests first.

### Adaptive concurrency

Static concurrency limits are hard to tune. Adaptive limiters, inspired by TCP congestion control algorithms such as Vegas and AIMD, adjust the allowed number of in-flight requests from measured latency, cutting the limit when latency rises above the baseline.

## Exponential backoff with jitter

When a dependency fails, clients should retry, but immediate retries from many clients amplify the overload that caused the failure.

### Exponential backoff

Each retry waits longer than the last: base * 2^attempt, capped at a maximum such as 30 seconds. Retries also need a budget, either a maximum attempt count or a total deadline, and should only be applied to errors that are likely transient, such as timeouts, 429 and 503 responses.

### Why jitter matters

If thousands of clients fail at the same moment, plain exponential backoff makes them all retry at the same moments too, producing synchronized waves of traffic: a thundering herd. Adding randomness spreads retries out. With full jitter the sleep is a uniform random value between zero and the exponential delay; with equal jitter it is half the delay plus a random half. Simulations published by AWS show full jitter completes the work with the fewest total calls.

### Retry amplification

Retrying at every layer of a deep call graph multiplies attempts: three layers each retrying three times can turn one user request into 27 calls to the bottom service. Retry only at one layer, honour Retry-After headers, and combine retries with a circuit breaker.

## Circuit breakers

A circuit breaker stops a service from repeatedly calling a dependency that is failing, giving the dependency time to recover and failing fast for callers.

### States

In the closed state calls pass through and failures are counted in a rolling window. When the failure rate crosses a threshold, for example 50 percent of at least 20 calls, the breaker opens and calls fail immediately without touching the network. After a cool-down period it moves to half-open and lets a few trial requests through; success closes the breaker, failure opens it again.

### Design choices

Count slow calls as failures, because a dependency that answers in 30 seconds is as harmful as one that errors. Keep a separate breaker per downstream host or endpoint so one bad replica does not cut off healthy ones. Pair the breaker with a fallback, such as a cached value or a degraded response, and expose its state as a metric.

### Related patterns

Bulkheads isolate resources, for example a dedicated connection pool per dependency, so one slow dependency cannot exhaust every thread. Timeouts bound each call. Load shedding rejects work at the server when it is already saturated.
