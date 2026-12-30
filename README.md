# Physics-Grounded & Control-Plane AI (Apache-2.0)

Zero-dependency (Python standard library only) deterministic engines for:
1. **Physics-Grounded AI (`physics_ai/`)** — RK4 2D mechanics, air drag, bounce/fracture, thermodynamics, energy conservation invariant auditor, counterfactual What-If, and inverse physics solvers.
2. **LLM Control Plane (`control_plane/`)** — Policy-as-Code HTTP gateway, Taint Tracking (indirect prompt injection defense), HMAC-SHA256 signed approval tokens (TOCTOU/replay defense), cumulative risk budget (smurfing defense), counterfactual repair hints, What-If policy replay, GDPR cascading forget, and SHA-256 audit log chain.

---

## Quick Start

```bash
# Physics-Grounded AI + SVG HTML report
python3 physics_ai/physics_grounded_ai.py --html physics_ai/physics_ai_report.html
python3 physics_ai/physics_grounded_ai.py --bench

# LLM Control Plane HTTP Gateway E2E self-test
python3 control_plane/llm_control_plane_server.py --policy control_plane/policy.json --self-test

# Advanced Control Plane (Risk Budget + Repair Hints + What-If Replay)
python3 control_plane/llm_control_plane_v2.py
```

## License

Apache License 2.0 (see `LICENSE`).

## Maintenance Status & Disclaimer

This repository is published as-is for archival and reference purposes only. It is not actively maintained and no future updates are planned. Issues and Pull Requests are not accepted; bug reports, feature requests, and pull requests will not be reviewed or merged. The code and documentation include AI-generated content, and real-world behavior and safety constraints have not been verified. No warranty is provided. Use, modification, and redistribution are at your own risk; you are welcome to fork and continue development independently. Licensed under the Apache License 2.0.
