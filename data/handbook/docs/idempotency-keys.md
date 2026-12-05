# Idempotency keys

A client that times out cannot tell whether its request was processed. Retrying a non-idempotent operation such as "charge this card" could then charge twice. Idempotency keys make retries safe.

## Protocol

The client generates a unique key, usually a UUID, and sends it in an Idempotency-Key header. The server stores the key together with a fingerprint of the request and, once processing finishes, the response. A repeated request with the same key returns the stored response instead of executing again. A repeated key with a different request body is rejected with 422 because it signals a client bug.

## Concurrency

Two copies of the same request can arrive at once. The server must insert the key with a unique constraint before doing any work, and the loser of the race either waits or returns 409 Conflict while the first request is still in progress.

## Retention

Keys are kept for a bounded period, commonly 24 hours, after which a retry is treated as a new request. Payment APIs such as Stripe popularised this design. On the consumer side of a message queue the same idea appears as an inbox or processed-messages table keyed by message id.
