"""GCS replay mailbox with optional Pub/Sub delivery for Boxer workers."""

import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from gcp_worker.mailbox import (
    MAX_JOB_SECONDS,
    PUBLICATION_GRACE,
    InvalidRequest,
    process,
)

log = logging.getLogger(__name__)


def _run_child(command, timeout):
    child = subprocess.Popen(command, start_new_session=True)
    try:
        return_code = child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        raise
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def _run_replay(request, remaining, attempt):
    job = request["jobId"]
    result = {"version": 1, "jobId": job, "status": "failed", "error": "worker_failed"}
    if remaining <= 0:
        result["error"] = "deadline_exceeded_before_start"
        return result

    try:
        with tempfile.TemporaryDirectory(prefix="boxer-replay-") as directory:
            scratch = Path(directory)
            request_path = scratch / "request.json"
            request_path.write_text(json.dumps(request))
            command = [
                sys.executable,
                "-m",
                "gcp_worker.execute",
                str(request_path),
                str(scratch),
                str(remaining),
            ]
            if attempt is not None:
                command.append(str(attempt))
            _run_child(command, remaining)
            return json.loads((scratch / "result.json").read_text())
    except subprocess.TimeoutExpired:
        result["error"] = "deadline_exceeded"
    except Exception:
        log.exception("Boxer replay failed: %s", job)
    return result


def _notification_blob(message, bucket):
    payload = json.loads(message.data)
    if not isinstance(payload, dict):
        raise ValueError("Notification payload must be an object")
    name = payload.get("name")
    if payload.get("bucket") != bucket.name:
        raise ValueError("Notification bucket does not match")
    if not isinstance(name, str) or not re.fullmatch(
        r"requests/[a-f0-9]{32}\.json", name
    ):
        raise ValueError("Notification is not a Boxer request")
    generation = payload.get("generation")
    if not isinstance(generation, str) or not generation.isdecimal():
        raise ValueError("Notification has no valid generation")
    return bucket.blob(name, generation=int(generation))


def handle_notification(message, bucket, worker_timeout):
    try:
        blob = _notification_blob(message, bucket)
    except ValueError:
        log.exception("Discarding invalid Boxer notification: %s", message.message_id)
        message.ack()
        return
    try:
        complete = process(blob, bucket, worker_timeout, _run_replay)
    except InvalidRequest:
        log.exception("Discarding invalid Boxer request: %s", blob.name)
        message.ack()
        return
    except Exception:
        log.exception("Boxer notification failed and will be retried")
        message.nack()
        return
    if complete:
        message.ack()
    else:
        message.nack()


def poll_once(bucket, worker_timeout):
    for blob in bucket.list_blobs(prefix="requests/", timeout=30):
        try:
            process(blob, bucket, worker_timeout, _run_replay)
        except InvalidRequest:
            log.exception("Skipping invalid Boxer request: %s", blob.name)
        except Exception:
            log.exception("Boxer request will be retried: %s", blob.name)


def run_subscription(bucket, worker_timeout, subscription):
    from google.cloud import pubsub_v1

    with pubsub_v1.SubscriberClient() as subscriber:
        project = os.environ["GOOGLE_CLOUD_PROJECT"]
        path = (
            subscription
            if subscription.startswith("projects/")
            else subscriber.subscription_path(project, subscription)
        )
        future = subscriber.subscribe(
            path,
            lambda message: handle_notification(message, bucket, worker_timeout),
            flow_control=pubsub_v1.types.FlowControl(
                max_messages=1, max_lease_duration=worker_timeout + PUBLICATION_GRACE
            ),
            await_callbacks_on_shutdown=True,
        )
        log.info("Boxer Pub/Sub worker ready: %s", path)
        future.result()


def main():
    import torch
    from google.cloud import storage

    logging.basicConfig(level=logging.INFO)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required; CPU fallback is disabled")
    torch.empty(1, device="cuda").sum().item()
    bucket = storage.Client().bucket(os.environ["BOXER_REPLAY_BUCKET"])
    timeout = int(os.environ.get("BOXER_JOB_TIMEOUT_SECONDS", "1800"))
    if not 1 <= timeout <= MAX_JOB_SECONDS:
        raise ValueError("Boxer job timeout must be 1..3600 seconds")
    subscription = os.environ.get("BOXER_REPLAY_SUBSCRIPTION")
    if subscription:
        run_subscription(bucket, timeout, subscription)
        return
    while True:
        try:
            poll_once(bucket, timeout)
        except Exception:
            log.exception("Boxer mailbox poll failed")
        time.sleep(5)


if __name__ == "__main__":
    main()
