# Distributed tracing and context propagation

A trace follows one request across services. It is a tree of spans, each recording an operation's name, start time, duration, attributes and parent span.

## Context propagation

For spans in different services to join one trace, the trace context must travel with the request. The W3C Trace Context standard defines the `traceparent` header, which carries a version, a 16-byte trace id, the 8-byte id of the parent span and trace flags such as sampled, plus an optional `tracestate` header for vendor data. OpenTelemetry propagators inject this header into outgoing HTTP requests and message headers, and extract it on the receiving side. Asynchronous work such as queue consumers should start a span linked to, or a child of, the producer's context.

## Sampling

Recording every trace is expensive. Head sampling decides at the root, for example keeping 10 percent, and propagates the decision. Tail sampling buffers complete traces in a collector and keeps those with errors or high latency, which captures interesting traces but needs more memory.

## Correlating signals

Writing the trace id into every log line and attaching exemplars to latency histograms lets you jump from a metric spike to an example trace and its logs.
