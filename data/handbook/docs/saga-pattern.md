# The saga pattern

A saga is a sequence of local transactions, one per service, where each step publishes an event or command that triggers the next. If a step fails, the saga runs compensating transactions for the steps that already succeeded.

## Orchestration and choreography

In an orchestrated saga a central orchestrator tells each participant what to do and tracks the state in a state machine. In a choreographed saga services react to each other's events with no central coordinator. Orchestration is easier to reason about and to monitor once there are more than three or four steps.

## Compensations

A compensation semantically undoes a step: refund a payment, release reserved inventory, cancel a shipment. Compensations must be idempotent and must be able to run even if the original step's outcome is unknown, so a "cancel" that arrives before the "reserve" has to be remembered as a tombstone.

## Isolation anomalies

Sagas are not isolated. Another request can observe intermediate state, such as an order that is reserved but not yet paid. Countermeasures include semantic locks (a PENDING status), commutative updates, and re-reading values before acting on them. Every saga should also have a deadline after which a timeout triggers compensation.
