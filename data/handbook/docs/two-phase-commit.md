# Two-phase commit

Two-phase commit (2PC) makes a transaction that spans several databases or services either commit everywhere or nowhere.

## Protocol

A coordinator sends PREPARE to every participant. Each participant writes its changes and a prepare record to durable storage, holds its locks, and votes YES or NO. If every vote is YES the coordinator logs the commit decision and sends COMMIT; otherwise it sends ABORT. Participants release locks only after applying the decision.

## The blocking problem

A participant that voted YES may not decide on its own. If the coordinator crashes after collecting votes but before sending the decision, prepared participants are stuck holding locks until the coordinator recovers. This makes 2PC a poor fit across independent services owned by different teams. XA transactions in Java and PREPARE TRANSACTION in PostgreSQL implement this protocol.

## Alternatives

Three-phase commit reduces blocking but assumes a synchronous network. In microservice architectures the usual alternative is a saga, which gives up isolation in exchange for availability, and the transactional outbox to make local writes and message publication atomic.
