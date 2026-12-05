# The TLS 1.3 handshake

TLS 1.3 authenticates the server and establishes encryption keys in a single round trip, down from two in TLS 1.2.

## Flow

The client sends ClientHello with supported cipher suites and a key share, an ephemeral Diffie-Hellman public key, usually for X25519. The server replies with ServerHello and its own key share; both sides can now derive the handshake keys. The rest of the server's messages are already encrypted: EncryptedExtensions, its Certificate, CertificateVerify (a signature over the handshake transcript proving possession of the private key) and Finished. The client verifies the certificate chain against trusted roots, checks the hostname, and sends its own Finished.

## Forward secrecy

Every connection uses fresh ephemeral keys, so stealing the server's long-term private key later does not decrypt recorded traffic. TLS 1.3 removed static RSA key exchange for this reason.

## Resumption and 0-RTT

A returning client can resume with a pre-shared key from a session ticket. With 0-RTT it may even send application data in its first flight, but that early data can be replayed by an attacker, so servers should accept it only for idempotent requests.
