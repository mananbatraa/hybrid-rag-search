# Caching strategies

Caching trades freshness for latency and load. The pattern decides who writes the cache and when.

## Cache-aside

The application reads from the cache and, on a miss, loads from the database and populates the cache. Writes go to the database and then delete the cache entry. Deleting rather than updating avoids racing writers leaving a stale value, though a read that started before the write can still repopulate an old value, so entries also need a TTL.

## Read-through and write-through

With read-through, the cache itself loads missing entries from the database. With write-through, every write goes to the cache and synchronously to the database, keeping them consistent at the cost of write latency. Write-behind (write-back) acknowledges after updating the cache and flushes to the database asynchronously, which is fast but can lose writes if the cache node fails.

## Invalidation

Time-based expiry is simple but serves stale data until the TTL passes. Event-driven invalidation subscribes to change events, for example from change data capture, and deletes affected keys. Versioned keys embed a version number so that a change simply makes old keys unreachable.
