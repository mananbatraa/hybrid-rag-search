# Paxos in brief

Paxos, introduced by Leslie Lamport, lets a set of acceptors agree on a single value even when messages are lost or delayed and nodes crash and recover.

## Two phases

In phase 1 a proposer picks a ballot number and sends Prepare messages. Each acceptor promises to ignore lower ballots and reports the highest-numbered proposal it has already accepted. In phase 2, if a majority promised, the proposer sends Accept with the value from the highest reported proposal, or its own value if none was reported. A value is chosen once a majority accepts it.

## Multi-Paxos

Running both phases for every log slot is expensive. Multi-Paxos elects a distinguished proposer that runs phase 1 once for all future slots and then needs only phase 2 per command, which is essentially what Raft's leader does. Raft was designed to be easier to understand than Multi-Paxos and fixes details Paxos leaves open, such as how leaders are chosen and how logs are repaired.

## Liveness

Two proposers can keep pre-empting each other with ever higher ballots, so Paxos alone guarantees safety but not progress. Practical systems add a leader election with randomized backoff.
