# Operations and security

Observing production systems and protecting the traffic and credentials they depend on.

## Distributed tracing and context propagation

A trace follows one request across services. It is a tree of spans, each recording an operation's name, start time, duration, attributes and parent span.

### Context propagation

For spans in different services to join one trace, the trace context must travel with the request. The W3C Trace Context standard defines the `traceparent` header, which carries a version, a 16-byte trace id, the 8-byte id of the parent span and trace flags such as sampled, plus an optional `tracestate` header for vendor data. OpenTelemetry propagators inject this header into outgoing HTTP requests and message headers, and extract it on the receiving side. Asynchronous work such as queue consumers should start a span linked to, or a child of, the producer's context.

### Sampling

Recording every trace is expensive. Head sampling decides at the root, for example keeping 10 percent, and propagates the decision. Tail sampling buffers complete traces in a collector and keeps those with errors or high latency, which captures interesting traces but needs more memory.

### Correlating signals

Writing the trace id into every log line and attaching exemplars to latency histograms lets you jump from a metric spike to an example trace and its logs.

## SLOs, error budgets and burn-rate alerts

A service level objective is a target for a service level indicator over a window, for example 99.9 percent of requests succeed over 30 days.

### Error budgets

The error budget is the allowed unreliability: with a 99.9 percent target, 0.1 percent of requests in the window may fail. When the budget is spent, teams slow feature releases and prioritize reliability work. The budget turns reliability into a shared, quantitative trade-off instead of an argument.

### Burn rate

Burn rate is how fast the budget is being consumed relative to the rate that would exactly exhaust it at the end of the window. A burn rate of 1 uses the whole budget in 30 days; a burn rate of 14.4 uses 2 percent of a 30-day budget in one hour.

### Multiwindow, multi-burn-rate alerts

The Google SRE workbook recommends paging when the burn rate exceeds 14.4 over both a 1-hour and a 5-minute window, and also when it exceeds 6 over 6 hours and 30 minutes; a slower burn of 1 over three days opens a ticket instead. The long window gives significance, while the short window makes the alert reset quickly once the problem is fixed. This approach has better precision and recall than alerting on a raw error-rate threshold.

## The TLS 1.3 handshake

TLS 1.3 authenticates the server and establishes encryption keys in a single round trip, down from two in TLS 1.2.

### Flow

The client sends ClientHello with supported cipher suites and a key share, an ephemeral Diffie-Hellman public key, usually for X25519. The server replies with ServerHello and its own key share; both sides can now derive the handshake keys. The rest of the server's messages are already encrypted: EncryptedExtensions, its Certificate, CertificateVerify (a signature over the handshake transcript proving possession of the private key) and Finished. The client verifies the certificate chain against trusted roots, checks the hostname, and sends its own Finished.

### Forward secrecy

Every connection uses fresh ephemeral keys, so stealing the server's long-term private key later does not decrypt recorded traffic. TLS 1.3 removed static RSA key exchange for this reason.

### Resumption and 0-RTT

A returning client can resume with a pre-shared key from a session ticket. With 0-RTT it may even send application data in its first flight, but that early data can be replayed by an attacker, so servers should accept it only for idempotent requests.

## Access tokens, refresh tokens and JWTs

OAuth 2.0 separates short-lived access tokens, presented to APIs on every request, from long-lived refresh tokens used only to obtain new access tokens.

### JWT access tokens

A JSON Web Token has a header, a payload of claims (issuer, subject, audience, expiry `exp`) and a signature. APIs validate it locally by checking the signature, typically RS256 or EdDSA with keys fetched from the issuer's JWKS endpoint, plus the expiry and audience. Because validation needs no database lookup, a JWT cannot easily be revoked before it expires, so access tokens should live minutes, not days. Never accept the `none` algorithm.

### Refresh token rotation

Each time a refresh token is used, the server issues a new one and invalidates the old one. If an old refresh token is ever presented again, the token was stolen or leaked, so the server revokes the entire token family and forces the user to sign in again. This is called reuse detection.

### Storage

In browsers, refresh tokens belong in HttpOnly, Secure, SameSite cookies, which page scripts cannot read, rather than in localStorage where any cross-site scripting bug can steal them. Public clients such as single-page and mobile apps must use the authorization code flow with PKCE.
