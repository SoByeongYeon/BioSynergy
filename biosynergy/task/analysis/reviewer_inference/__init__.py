"""Durable orchestration and reporting for reviewer-facing inference analyses.

The package intentionally contains no model or evaluator implementation.  It
defines the immutable protocol, job queue, success-marker, and reporting
contracts used by the inference-only R/U/S analyses.
"""

from .contract import SCHEMA_VERSION, ContractError, sha256_json

__all__ = ["SCHEMA_VERSION", "ContractError", "sha256_json"]
