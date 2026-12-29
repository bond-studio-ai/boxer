"""Coordinate replay attempts using generation-checked GCS objects."""

import json
import logging
import time

from google.api_core.exceptions import GoogleAPIError, NotFound, PreconditionFailed

from gcp_worker.contract import validate

# Cover child shutdown and publication even when inference uses its full budget.
PUBLICATION_GRACE = 300
MAX_JOB_SECONDS = 3600
log = logging.getLogger(__name__)


class InvalidRequest(ValueError):
    """The request itself is invalid and redelivery cannot fix it."""


def _read_request(blob):
    try:
        data = blob.download_as_bytes(timeout=30)
    except NotFound:
        return None
    try:
        request = json.loads(data)
        job = validate(request)
        if blob.name != f"requests/{job}.json":
            raise ValueError("Request object name does not match job")
    except (ValueError, TypeError, OverflowError) as error:
        raise InvalidRequest(str(error)) from error
    return request


def _settle(bucket, request, worker_timeout, run):
    """Fence both takeover and completion on the same object generation."""
    name = f"claims/{request['jobId']}.json"
    prior = bucket.get_blob(name, timeout=30)
    generation = 0
    if prior is not None:
        state = json.loads(prior.download_as_bytes(timeout=30))
        if "result" in state:
            # A prior delivery committed the outcome but may have lost the upload.
            return state["result"]
        if "leaseUntil" in state:
            lease_until = state["leaseUntil"]
        else:
            # Legacy claims contain only claimedAt. Allow the longest valid run.
            lease_until = (
                min(state["claimedAt"] + MAX_JOB_SECONDS, request["expiresAt"])
                + PUBLICATION_GRACE
            )
        if time.time() < lease_until:
            return None
        generation = prior.generation

    now = time.time()
    deadline = min(now + worker_timeout, request["expiresAt"])
    lease = {"claimedAt": now, "leaseUntil": max(deadline, now) + PUBLICATION_GRACE}
    claim = bucket.blob(name)
    try:
        claim.upload_from_string(
            json.dumps(lease), if_generation_match=generation, timeout=30
        )
    except PreconditionFailed:
        return None

    # A retry must never reuse files left by an interrupted attempt.
    attempt = claim.generation if prior is not None else None
    try:
        result = run(request, deadline - time.time(), attempt)
    except Exception:
        # Keep the generation for retry-specific artifact paths, and let another
        # delivery proceed immediately if this attempt still owns the claim.
        lease["leaseUntil"] = 0
        try:
            bucket.blob(name).upload_from_string(
                json.dumps(lease), if_generation_match=claim.generation, timeout=30
            )
        except PreconditionFailed:
            pass  # A new owner may already have acquired the lease.
        except (GoogleAPIError, OSError):
            log.exception("Could not release Boxer claim %s; it will expire", name)
        raise
    try:
        bucket.blob(name).upload_from_string(
            json.dumps({"result": result}),
            if_generation_match=claim.generation,
            timeout=30,
        )
    except PreconditionFailed:
        return None
    return result


def process(blob, bucket, worker_timeout, run):
    """Return False only if another attempt owns this unfinished request."""
    request = _read_request(blob)
    if request is None:
        return True
    result_blob = bucket.blob(f"results/{request['jobId']}.json")
    if not result_blob.exists(timeout=30):
        result = _settle(bucket, request, worker_timeout, run)
        if result is None:
            return False
        try:
            result_blob.upload_from_string(
                json.dumps(result),
                content_type="application/json",
                if_generation_match=0,
                timeout=30,
            )
        except PreconditionFailed:
            # Another delivery published the committed result first.
            pass

    try:
        blob.delete(if_generation_match=blob.generation, timeout=30)
    except NotFound:
        pass
    return True
