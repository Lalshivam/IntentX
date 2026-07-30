# End-to-end scalability commercialization plan

## Objective
Ship a secure, multi-tenant, self-serve, billable SaaS platform from current prototype with production-grade reliability and measurable model quality.

## Delivery gates
1. Security gate passed (no RCE route, auth on all APIs, secrets externalized, prod serving stack, upload validation).
2. Multi-tenant/runtime gate passed (per-camera isolated workers, Postgres entities, RTSP ingest).
3. Model-quality gate passed (classifier in production + false-positive tracking + feedback loop).
4. Alerting/evidence gate passed (clip-backed alerts delivered by SMS/email/push).
5. Self-serve gate passed (signup-to-live camera flow).
6. Monetization gate passed (Stripe billing, RBAC, org/site hierarchy).
7. Scale gate passed (containerized autoscaling + observability SLOs).

## Phase-by-phase execution focus
- Phase 0 (1-2w): Security hardening + production safety.
- Phase 1 (3-5w): Multi-tenant worker and persistence architecture.
- Phase 2 (4-6w): Learned scoring and FPR control.
- Phase 3 (2-3w): Alerts and evidence storage/review.
- Phase 4 (2-4w): Self-serve onboarding.
- Phase 5 (2-3w): Billing + SaaS shell.
- Phase 6 (ongoing): Cloud scale and monitoring.

## Immediate milestone (now)
Start Phase 0 in repo with vertical slice:
1. Remove browser terminal/shell execution endpoint.
2. Enforce auth middleware on all API routes.
3. Move secrets to env/config provider.
4. Add upload validation (type + size).
5. Run app with gunicorn behind reverse proxy profile.
6. Validate with targeted tests/smoke checks.

