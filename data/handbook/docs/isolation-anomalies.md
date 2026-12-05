# Isolation levels and anomalies

SQL isolation levels are defined by which anomalies they prevent.

## Common anomalies

- Dirty read: reading data written by a transaction that has not committed.
- Non-repeatable read: reading the same row twice and getting different values.
- Phantom read: re-running a range query and seeing new rows.
- Lost update: two transactions read a value, both modify it, and one overwrites the other.
- Write skew: two transactions read overlapping data, then update different rows, and together violate a constraint neither violated alone. The classic example is two on-call doctors who both check that someone else is on call and both go off call.

## Levels

READ COMMITTED prevents dirty reads and is the default in PostgreSQL. REPEATABLE READ in PostgreSQL is snapshot isolation, which also prevents lost updates but still permits write skew. SERIALIZABLE prevents all of them; PostgreSQL implements it with serializable snapshot isolation (SSI), which tracks read-write dependencies and aborts one transaction with SQLSTATE 40001, serialization_failure. Applications using SERIALIZABLE must therefore retry aborted transactions.

## Explicit locking

Without SERIALIZABLE, `SELECT ... FOR UPDATE` locks the rows read so that a concurrent writer waits, preventing lost updates and write skew on those rows.
