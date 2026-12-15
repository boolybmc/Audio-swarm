"""Manual Colab burst notebook/bundle builder (zero headless automation, auto-unassign)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from packages.contracts import JobTicket, TrackManifest


def _resolve_config_path(filename: str, *, anchor_file: str | Path = __file__) -> Path:
    """Resolve `config/<filename>` by walking ancestors without fixed `parents[N]` indexing."""
    resolved = Path(anchor_file).resolve()
    for base in (resolved.parent, *resolved.parents):
        candidate = base / "config" / filename
        if candidate.is_file():
            return candidate
    return Path("/root/config") / filename


DEFAULT_COMPUTE_POLICY_PATH = _resolve_config_path("compute_policy.yaml")


class ColabPolicyViolationError(ValueError):
    """Raised when a Manual Colab bundle violates `compute_policy.yaml` guardrails."""


@dataclass(frozen=True)
class ManualColabPolicy:
    """Manual Colab policy loaded from `config/compute_policy.yaml`."""

    enabled: bool = True
    headless_automation: bool = False
    auto_unassign_on_finish: bool = True


@dataclass(frozen=True)
class ColabManualBundle:
    """Generated manual Colab `.ipynb` notebook paired with its updated `JobTicket`."""

    notebook_path: Path
    updated_ticket: JobTicket
    notebook_json: dict[str, Any]


def load_colab_policy(policy_path: Path | None = None) -> ManualColabPolicy:
    """Load `providers.manual_colab_burst` from `config/compute_policy.yaml`."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
    if policy_path is None and not resolved.is_file():
        return ManualColabPolicy()
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    cfg = raw.get("providers", {}).get("manual_colab_burst", {})
    return ManualColabPolicy(
        enabled=bool(cfg.get("enabled", True)),
        headless_automation=bool(cfg.get("headless_automation", False)),
        auto_unassign_on_finish=bool(cfg.get("auto_unassign_on_finish", True)),
    )


def build_manual_colab_bundle(
    ticket: JobTicket,
    manifest: TrackManifest,
    output_dir: Path,
    *,
    headless_automation: bool = False,
    auto_unassign_on_finish: bool = True,
    policy_path: Path | None = None,
) -> ColabManualBundle:
    """Generate a manual Colab notebook and set `JobTicket.status='pending_manual_colab'`."""
    policy = load_colab_policy(policy_path)
    if not policy.enabled:
        raise ColabPolicyViolationError("Manual Colab burst provider is disabled")
    if headless_automation and not policy.headless_automation:
        raise ColabPolicyViolationError(
            "Headless Colab automation is strictly forbidden; user must click Run manually"
        )
    if policy.auto_unassign_on_finish and not auto_unassign_on_finish:
        raise ColabPolicyViolationError(
            "auto_unassign_on_finish must be True to protect free Colab GPU quota"
        )

    updated_ticket = ticket.model_copy(
        update={
            "status": "pending_manual_colab",
            "compute_tier": "manual_colab",
        }
    )

    cells: list[dict[str, Any]] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# Audio-swarm Manual Colab Burst — Job `{updated_ticket.job_id}`\n",
                f"- **Track:** `{manifest.original_filename}` (`{manifest.target_genre}`)\n",
                "- **Policy:** Manual user execution only (`headless_automation=False`).\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                f'JOB_ID = "{updated_ticket.job_id}"\n',
                f'TRACK_ID = "{manifest.track_id}"\n',
                f'STAGING_B2_KEY = "{manifest.staging_b2_key}"\n',
                f'TARGET_GENRE = "{manifest.target_genre}"\n',
                'print("Ready to execute Audio-swarm burst job:", JOB_ID, TARGET_GENRE)\n',
            ],
        },
    ]

    if auto_unassign_on_finish:
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Auto-unassign Colab runtime on finish to preserve free GPU quota\n",
                    "try:\n",
                    "    from google.colab import runtime\n",
                    "    runtime.unassign()\n",
                    "except ImportError:\n",
                    '    print("google.colab.runtime unavailable outside Colab")\n',
                ],
            }
        )

    notebook_json: dict[str, Any] = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": f"audio_swarm_{updated_ticket.job_id}.ipynb"},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = output_dir / f"colab_burst_{updated_ticket.job_id}.ipynb"
    notebook_path.write_text(json.dumps(notebook_json, indent=2) + "\n", encoding="utf-8")

    return ColabManualBundle(
        notebook_path=notebook_path,
        updated_ticket=updated_ticket,
        notebook_json=notebook_json,
    )
