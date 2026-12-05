# Backpressure

Backpressure is how a slow consumer signals a fast producer to slow down, instead of letting queues grow until memory runs out.

## Bounded queues

Every queue between stages should be bounded. When it is full the producer must block, drop work, or fail fast. Unbounded queues hide overload: latency grows with queue length while throughput stays flat, and the process eventually crashes. Little's law, L = λW, relates the number of items in a system to arrival rate and time in system, which shows how quickly latency grows as a queue fills.

## Mechanisms

TCP flow control applies backpressure with the receive window. Reactive Streams has subscribers request n items at a time. Go channels block a sender when the buffer is full. At a service boundary, return 503 or 429 so clients back off, and shed load by rejecting the lowest-priority requests first.

## Adaptive concurrency

Static concurrency limits are hard to tune. Adaptive limiters, inspired by TCP congestion control algorithms such as Vegas and AIMD, adjust the allowed number of in-flight requests from measured latency, cutting the limit when latency rises above the baseline.
