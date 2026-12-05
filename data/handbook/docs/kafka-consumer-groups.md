# Kafka consumer groups and offsets

Kafka scales consumption by splitting a topic into partitions and assigning each partition to exactly one consumer within a consumer group.

## Partitions and ordering

Messages with the same key go to the same partition, and order is guaranteed only within a partition. The number of partitions caps the parallelism of a group: extra consumers beyond the partition count sit idle.

## Offsets and delivery semantics

Each group commits the offset of the next message to read per partition. Committing after processing gives at-least-once delivery, since a crash before the commit replays messages. Committing before processing gives at-most-once. Exactly-once processing within Kafka uses idempotent producers and transactions that commit offsets and output atomically.

## Rebalancing

When a consumer joins, leaves or stops polling, the group rebalances partitions. If processing a batch takes longer than `max.poll.interval.ms` (five minutes by default), the consumer is considered dead and its partitions are reassigned, which commonly causes duplicate processing. Cooperative incremental rebalancing moves only the partitions that need to move instead of stopping the whole group. Consumer lag, the difference between the latest offset and the committed offset, is the key health metric.
