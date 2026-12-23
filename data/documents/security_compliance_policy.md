# NovaCloud Security, Privacy & Compliance Policy

## Certifications & Audits
- **SOC 2 Type II**: Audited annually in November by an independent assessor. Covers Security, Availability, and Confidentiality trust criteria.
- **HIPAA Readiness**: Available on the Enterprise Healthcare add-on via signed Business Associate Agreement (BAA). Requires customer-managed KMS keys and zero-data-retention mode.
- **ISO 27001**: Certified across all production Kubernetes clusters and control-plane databases.

## Encryption & Data Residency
- All customer payloads are encrypted in transit with **TLS 1.3** and at rest with **AES-256-GCM**.
- EU-resident tenants must pin both vector storage and LLM inference routing to `eu-west-1` (Dublin) or the upcoming `eu-central-1` (Frankfurt) region.
- Raw user prompts are never used for foundation model training under NovaCloud's zero-retention enterprise DPA.

## Incident Notification SLA
- **Severity 1 (P1 / SEV-1)**: Critical outage or confirmed data exposure. Affected customers must be notified within **1 hour** of triage, with a formal root-cause postmortem published within **5 business days**.
- **Severity 2 (P2 / SEV-2)**: Degraded latency or partial regional impact. Notification within **4 hours**.

## EU AI Act Readiness
NovaCloud is classifying AgentGuard audit logs, human-override hooks, and traceability exports as mandatory compliance controls for high-risk customer deployments ahead of the EU AI Act enforcement milestones.
