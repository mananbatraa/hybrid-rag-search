# Transactional outbox

Writing to a database and then publishing a message to a broker is a dual write: if the process crashes between the two, the database and the rest of the system disagree.

## How it works

The service writes the business change and an outbox row describing the event in the same local database transaction. A separate relay process reads unpublished outbox rows in order, publishes them to the broker (Kafka, NATS JetStream, RabbitMQ) and marks them as sent. Because the event is committed atomically with the state change, no event is lost and none is published for a rolled-back change.

## Relay strategies

A polling relay selects rows with `SELECT ... FOR UPDATE SKIP LOCKED` so several relay instances can share the work, or uses a Postgres advisory lock so exactly one instance runs. Log-tailing relays such as Debezium read the write-ahead log instead of polling, which lowers latency and database load.

## Delivery semantics

The relay can crash after publishing but before marking the row, so consumers will see some events twice. The outbox therefore gives at-least-once delivery, and consumers must deduplicate, usually with an inbox table keyed by event id.
