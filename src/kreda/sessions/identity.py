from __future__ import annotations

import json
from hashlib import sha256

from kreda.contracts import Session


def compute_session_id(
    session: Session,
    *,
    identity_namespace: str | None = None,
) -> str:
    payload = {
        "dataset_version": session.dataset_version,
        "environment_version": session.environment_version,
        "policy_type": session.policy_type,
        "policy_checkpoint": session.policy_checkpoint,
        "seed": session.seed,
        "actions": [step.action.model_dump(mode="json") for step in session.steps],
    }
    if identity_namespace is not None:
        if not identity_namespace.strip():
            raise ValueError("identity_namespace must not be empty")
        payload["identity_namespace"] = identity_namespace
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def with_session_identity(
    session: Session,
    *,
    identity_namespace: str | None = None,
) -> Session:
    return session.model_copy(
        update={
            "session_id": compute_session_id(
                session,
                identity_namespace=identity_namespace,
            )
        }
    )


def pool_session_namespace(run_id: str, stage: str) -> str:
    return f"session-pool-v1:{run_id}:{stage}"
