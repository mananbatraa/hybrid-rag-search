# Raft leader election

Raft keeps a replicated log consistent by electing a single leader per term. Every node starts as a follower and waits for heartbeats from a leader.

## Election timeouts

If a follower hears nothing for its election timeout it becomes a candidate, increments its current term, votes for itself and sends RequestVote RPCs to every peer. Timeouts are randomized, typically between 150 and 300 milliseconds, so that two followers rarely time out together and split the vote. A candidate wins when it collects votes from a majority of the cluster; it then sends empty AppendEntries heartbeats to assert leadership.

## Voting rules

A node grants at most one vote per term, on a first-come basis. It refuses to vote for a candidate whose log is less up to date than its own, comparing the term of the last entry first and the log length second. This election restriction guarantees that every elected leader already holds all committed entries.

## Pre-vote and check-quorum

A node that was partitioned away keeps incrementing its term and, when it rejoins, forces a needless election. The pre-vote extension makes a would-be candidate first ask whether peers would vote for it, without changing any term. Check-quorum makes a leader step down when it has not heard from a majority within an election timeout, so a minority leader cannot keep serving stale reads.
