# Transactions across boundaries

Correctness when a change spans a transaction, a network call or several services.

## Isolation levels and anomalies

SQL isolation levels are defined by which anomalies they prevent.

### Common anomalies

- Dirty read: reading data written by a transaction that has not committed.
- Non-repeatable read: reading the same row twice and getting different values.
- Phantom read: re-running a range query and seeing new rows.
- Lost update: two transactions read a value, both modify it, and one overwrites the other.
- Write skew: two transactions read overlapping data, then update different rows, and together violate a constraint neither violated alone. The classic example is two on-call doctors who both check that someone else is on call and both go off call.

### Levels

READ COMMITTED prevents dirty reads and is the default in PostgreSQL. REPEATABLE READ in PostgreSQL is snapshot isolation, which also prevents lost updates but still permits write skew. SERIALIZABLE prevents all of them; PostgreSQL implements it with serializable snapshot isolation (SSI), which tracks read-write dependencies and aborts one transaction with SQLSTATE 40001, serialization_failure. Applications using SERIALIZABLE must therefore retry aborted transactions.

### Explicit locking

Without SERIALIZABLE, `SELECT ... FOR UPDATE` locks the rows read so that a concurrent writer waits, preventing lost updates and write skew on those rows.

## Two-phase commit

Two-phase commit (2PC) makes a transaction that spans several databases or services either commit everywhere or nowhere.

### Protocol

A coordinator sends PREPARE to every participant. Each participant writes its changes and a prepare record to durable storage, holds its locks, and votes YES or NO. If every vote is YES the coordinator logs the commit decision and sends COMMIT; otherwise it sends ABORT. Participants release locks only after applying the decision.

### The blocking problem

A participant that voted YES may not decide on its own. If the coordinator crashes after collecting votes but before sending the decision, prepared participants are stuck holding locks until the coordinator recovers. This makes 2PC a poor fit across independent services owned by different teams. XA transactions in Java and PREPARE TRANSACTION in PostgreSQL implement this protocol.

### Alternatives

Three-phase commit reduces blocking but assumes a synchronous network. In microservice architectures the usual alternative is a saga, which gives up isolation in exchange for availability, and the transactional outbox to make local writes and message publication atomic.

## Idempotency keys

A client that times out cannot tell whether its request was processed. Retrying a non-idempotent operation such as "charge this card" could then charge twice. Idempotency keys make retries safe.

### Protocol

The client generates a unique key, usually a UUID, and sends it in an Idempotency-Key header. The server stores the key together with a fingerprint of the request and, once processing finishes, the response. A repeated request with the same key returns the stored response instead of executing again. A repeated key with a different request body is rejected with 422 because it signals a client bug.

### Concurrency

Two copies of the same request can arrive at once. The server must insert the key with a unique constraint before doing any work, and the loser of the race either waits or returns 409 Conflict while the first request is still in progress.

### Retention

Keys are kept for a bounded period, commonly 24 hours, after which a retry is treated as a new request. Payment APIs such as Stripe popularised this design. On the consumer side of a message queue the same idea appears as an inbox or processed-messages table keyed by message id.

## The saga pattern

A saga is a sequence of local transactions, one per service, where each step publishes an event or command that triggers the next. If a step fails, the saga runs compensating transactions for the steps that already succeeded.

### Orchestration and choreography

In an orchestrated saga a central orchestrator tells each participant what to do and tracks the state in a state machine. In a choreographed saga services react to each other's events with no central coordinator. Orchestration is easier to reason about and to monitor once there are more than three or four steps.

### Compensations

A compensation semantically undoes a step: refund a payment, release reserved inventory, cancel a shipment. Compensations must be idempotent and must be able to run even if the original step's outcome is unknown, so a "cancel" that arrives before the "reserve" has to be remembered as a tombstone.

### Isolation anomalies

Sagas are not isolated. Another request can observe intermediate state, such as an order that is reserved but not yet paid. Countermeasures include semantic locks (a PENDING status), commutative updates, and re-reading values before acting on them. Every saga should also have a deadline after which a timeout triggers compensation.

## Transactional outbox

Writing to a database and then publishing a message to a broker is a dual write: if the process crashes between the two, the database and the rest of the system disagree.

### How it works

The service writes the business change and an outbox row describing the event in the same local database transaction. A separate relay process reads unpublished outbox rows in order, publishes them to the broker (Kafka, NATS JetStream, RabbitMQ) and marks them as sent. Because the event is committed atomically with the state change, no event is lost and none is published for a rolled-back change.

### Relay strategies

A polling relay selects rows with `SELECT ... FOR UPDATE SKIP LOCKED` so several relay instances can share the work, or uses a Postgres advisory lock so exactly one instance runs. Log-tailing relays such as Debezium read the write-ahead log instead of polling, which lowers latency and database load.

### Delivery semantics

The relay can crash after publishing but before marking the row, so consumers will see some events twice. The outbox therefore gives at-least-once delivery, and consumers must deduplicate, usually with an inbox table keyed by event id.
