# Dead-letter queues

A dead-letter queue (DLQ) holds messages that could not be processed after repeated attempts, so one bad message does not block a partition or spin forever.

## When to dead-letter

Distinguish transient failures, such as a timeout from a downstream service, from permanent ones, such as a message that fails schema validation. Transient failures get retries with exponential backoff; permanent failures, and transient ones that exhaust the retry budget, go to the DLQ immediately. A message that keeps crashing the consumer is called a poison message.

## What to store

Keep the original payload unchanged together with headers describing the failure: the error, the number of attempts, the original topic and partition, and timestamps. Without this context operators cannot decide whether to replay or discard.

## Replay

A DLQ needs tooling: inspect messages, fix the bug, then replay them to the original topic. Replayed messages must be processed idempotently, because some may have partly succeeded the first time. Alert on DLQ depth and age; a DLQ nobody watches is just a slower way to lose data.
