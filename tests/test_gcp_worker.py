import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from google.api_core.exceptions import NotFound, PreconditionFailed, ServiceUnavailable

from gcp_worker.__main__ import (
    _notification_blob,
    _run_child,
    handle_notification,
    poll_once,
)
from gcp_worker.contract import INPUT_FILES, validate
from gcp_worker.execute import _args, execute
from gcp_worker.mailbox import process

JOB = "a" * 32


def request():
    return {
        "version": 1,
        "jobId": JOB,
        "inputs": {key: f"inputs/{JOB}/{name}" for key, name in INPUT_FILES.items()},
        "expiresAt": 2000000000,
    }


class ContractTests(unittest.TestCase):
    def test_accepts_bounded_request(self):
        self.assertEqual(validate(request()), JOB)

    def test_rejects_cross_job_input(self):
        value = request()
        value["inputs"]["video"] = f"inputs/{'b' * 32}/video.mp4"
        with self.assertRaisesRegex(ValueError, "does not belong"):
            validate(value)

    def test_rejects_unknown_setting(self):
        value = request()
        value["settings"] = {"callback": "https://example.com"}
        with self.assertRaisesRegex(ValueError, "Unknown"):
            validate(value)

    def test_rejects_fractional_frame_count(self):
        value = request()
        value["settings"] = {"maxFrames": 1.5}
        with self.assertRaisesRegex(ValueError, "integer"):
            validate(value)

    def test_cli_uses_headless_explicit_interface(self):
        with tempfile.TemporaryDirectory() as directory:
            args = _args(request(), Path(directory))
        self.assertIn("--skip_viz", args)
        self.assertIn("--point_cloud", args)
        self.assertNotIn("--force_cpu", args)

    def test_notification_rejects_non_object_payload(self):
        message = Mock(data=b"[]")
        with self.assertRaisesRegex(ValueError, "must be an object"):
            _notification_blob(message, Mock(name="boxer-replay"))

    @patch("gcp_worker.__main__.os.killpg")
    @patch("gcp_worker.__main__.subprocess.Popen")
    def test_timeout_kills_the_complete_inference_process_group(self, popen, killpg):
        child = popen.return_value
        child.pid = 123
        child.wait.side_effect = [subprocess.TimeoutExpired(["boxer"], 1), 0]
        with self.assertRaises(subprocess.TimeoutExpired):
            _run_child(["boxer"], 1)
        popen.assert_called_once_with(["boxer"], start_new_session=True)
        killpg.assert_called_once()
        self.assertEqual(child.wait.call_count, 2)

    @patch("gcp_worker.execute.subprocess.run")
    def test_uploads_only_declared_outputs(self, run):
        for attempt, prefix in ((None, f"outputs/{JOB}"), (22, f"outputs/{JOB}/22")):
            with (
                self.subTest(attempt=attempt),
                tempfile.TemporaryDirectory() as directory,
            ):
                scratch = Path(directory)

                def write_outputs(*_args, **_kwargs):
                    for filename in ("spatiallm_bboxes.txt", "boxer_3dbbs.csv"):
                        (scratch / "output" / filename).write_text("result")

                run.side_effect = write_outputs
                bucket = Mock()
                bucket.blob.return_value.download_to_filename.side_effect = (
                    lambda filename, **_: Path(filename).write_bytes(b"input")
                )
                result = execute(request(), bucket, scratch, 60, "test-gpu", attempt)
                self.assertEqual(result["status"], "succeeded")
                self.assertEqual(result["gpu"], "test-gpu")
                self.assertEqual(run.call_args.kwargs["timeout"], 60)
                uploads = [
                    call.args[0]
                    for call in bucket.blob.call_args_list
                    if call.args[0].startswith("outputs/")
                ]
                self.assertEqual(
                    uploads,
                    [f"{prefix}/spatiallm_bboxes.txt", f"{prefix}/boxer_3dbbs.csv"],
                )
                self.assertEqual(result["spatiallmBboxesPath"], uploads[0])
                self.assertEqual(result["boxes3dPath"], uploads[1])

    @patch("gcp_worker.execute.subprocess.run")
    def test_invalid_cli_input_is_terminal(self, run):
        run.side_effect = subprocess.CalledProcessError(os.EX_DATAERR, ["boxer"])
        with tempfile.TemporaryDirectory() as directory:
            result = execute(request(), Mock(), Path(directory), 60, "test-gpu")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "invalid_input")

    def test_input_download_error_is_retryable(self):
        bucket = Mock()
        bucket.blob.return_value.download_to_filename.side_effect = ServiceUnavailable(
            "retry"
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaises(ServiceUnavailable),
        ):
            execute(request(), bucket, Path(directory), 60, "test-gpu")


class MailboxTests(unittest.TestCase):
    def setUp(self):
        self.bucket = Mock()
        self.bucket.name = "boxer-replay"
        self.blob = Mock(generation=10)
        self.blob.name = f"requests/{JOB}.json"
        self.blob.download_as_bytes.return_value = json.dumps(request()).encode()
        self.result = Mock()
        self.result.exists.return_value = False
        self.claim = Mock(generation=22)
        objects = {
            self.blob.name: self.blob,
            f"claims/{JOB}.json": self.claim,
            f"results/{JOB}.json": self.result,
        }
        self.bucket.blob.side_effect = lambda name, **kwargs: objects[name]
        self.bucket.get_blob.return_value = None
        self.run = Mock(return_value={"jobId": JOB, "status": "succeeded"})
        self.message = Mock(
            data=json.dumps(
                {"name": self.blob.name, "bucket": self.bucket.name, "generation": "10"}
            ).encode()
        )
        clock = patch("gcp_worker.mailbox.time.time", return_value=10000)
        clock.start()
        self.addCleanup(clock.stop)

    def prior(self, state):
        prior = Mock(generation=11)
        prior.download_as_bytes.return_value = json.dumps(state).encode()
        self.bucket.get_blob.return_value = prior

    def test_abandoned_legacy_claim_recovered_with_compare_and_swap(self):
        self.prior({"claimedAt": 5})
        self.assertTrue(process(self.blob, self.bucket, 60, self.run))
        acquire, settle = self.claim.upload_from_string.call_args_list
        self.assertEqual(acquire.kwargs["if_generation_match"], 11)
        self.assertEqual(settle.kwargs["if_generation_match"], 22)
        self.run.assert_called_once_with(request(), 60, 22)
        self.assertEqual(
            self.result.upload_from_string.call_args.kwargs["if_generation_match"], 0
        )
        self.blob.delete.assert_called_once_with(if_generation_match=10, timeout=30)

    def test_new_delivery_is_not_lost_while_another_worker_is_running(self):
        self.prior({"claimedAt": 9999, "leaseUntil": 10060})
        handle_notification(self.message, self.bucket, 60)
        self.message.nack.assert_called_once()
        self.message.ack.assert_not_called()
        self.claim.upload_from_string.assert_not_called()
        self.blob.delete.assert_not_called()

    def test_child_failure_nacks_without_committing_and_releases_owned_claim(self):
        for return_code in (1, -9):
            with self.subTest(return_code=return_code):
                self.claim.reset_mock()
                self.message.reset_mock()
                failure = subprocess.CalledProcessError(return_code, ["boxer"])
                with (
                    patch("gcp_worker.__main__._run_child", side_effect=failure),
                    self.assertLogs("gcp_worker.__main__", level="ERROR"),
                ):
                    handle_notification(self.message, self.bucket, 60)

                self.message.nack.assert_called_once()
                self.message.ack.assert_not_called()
                self.result.upload_from_string.assert_not_called()
                self.blob.delete.assert_not_called()
                _, release = self.claim.upload_from_string.call_args_list
                state = json.loads(release.args[0])
                self.assertEqual(state, {"claimedAt": 10000, "leaseUntil": 0})
                self.assertEqual(release.kwargs["if_generation_match"], 22)

        self.prior(state)
        self.assertTrue(process(self.blob, self.bucket, 60, self.run))
        self.run.assert_called_once_with(request(), 60, 22)

    def test_only_one_worker_can_take_over_an_expired_lease(self):
        self.prior({"claimedAt": 9000, "leaseUntil": 9999})
        self.claim.upload_from_string.side_effect = PreconditionFailed("race")
        self.assertFalse(process(self.blob, self.bucket, 60, self.run))
        self.run.assert_not_called()
        self.blob.delete.assert_not_called()

    def test_superseded_worker_cannot_publish_or_delete_request(self):
        self.claim.upload_from_string.side_effect = [None, PreconditionFailed("stale")]
        self.assertFalse(process(self.blob, self.bucket, 60, self.run))
        self.run.assert_called_once_with(request(), 60, None)
        self.result.upload_from_string.assert_not_called()
        self.blob.delete.assert_not_called()

    def test_publication_retry_uses_durable_outcome_without_repeating_inference(self):
        self.result.upload_from_string.side_effect = [TimeoutError(), None]
        with self.assertRaises(TimeoutError):
            process(self.blob, self.bucket, 60, self.run)
        self.blob.delete.assert_not_called()
        committed = json.loads(self.claim.upload_from_string.call_args.args[0])
        self.prior(committed)
        self.assertTrue(process(self.blob, self.bucket, 60, self.run))
        self.run.assert_called_once()
        self.assertEqual(
            json.loads(self.result.upload_from_string.call_args.args[0]),
            self.run.return_value,
        )
        self.blob.delete.assert_called_once()

    def test_finished_request_only_needs_cleanup(self):
        self.result.exists.return_value = True
        handle_notification(self.message, self.bucket, 60)
        self.message.ack.assert_called_once()
        self.blob.delete.assert_called_once()
        self.bucket.get_blob.assert_not_called()

    def test_claim_read_race_is_retryable_even_if_request_not_found_is_terminal(self):
        self.bucket.get_blob.side_effect = NotFound("lost claim")
        with self.assertLogs("gcp_worker.__main__", level="ERROR"):
            handle_notification(self.message, self.bucket, 60)
        self.message.nack.assert_called_once()
        self.blob.download_as_bytes.side_effect = NotFound("gone")
        handle_notification(self.message, self.bucket, 60)
        self.message.ack.assert_called_once()

    def test_expired_request_is_terminal_without_launching_inference(self):
        self.blob.download_as_bytes.return_value = json.dumps(
            dict(request(), expiresAt=9000)
        ).encode()
        self.prior({"claimedAt": 8000})
        with patch("gcp_worker.__main__._run_child") as child:
            handle_notification(self.message, self.bucket, 60)
        child.assert_not_called()
        error = json.loads(self.result.upload_from_string.call_args.args[0])["error"]
        self.assertEqual(error, "deadline_exceeded_before_start")
        self.message.ack.assert_called_once()

    def test_duplicate_publication_and_cleanup_are_idempotent(self):
        self.result.upload_from_string.side_effect = PreconditionFailed("published")
        self.blob.delete.side_effect = NotFound("deleted")
        self.assertTrue(process(self.blob, self.bucket, 60, self.run))

    def test_poll_continues_past_malformed_and_transient_requests(self):
        bad = Mock()
        bad.download_as_bytes.return_value = b"invalid"
        transient = Mock()
        transient.download_as_bytes.side_effect = TimeoutError()
        self.bucket.list_blobs.return_value = [bad, transient, self.blob]
        with (
            patch("gcp_worker.__main__._run_replay", self.run),
            self.assertLogs("gcp_worker.__main__", level="ERROR") as logs,
        ):
            poll_once(self.bucket, 60)
        self.assertEqual(len(logs.output), 2)
        transient.delete.assert_not_called()
        self.run.assert_called_once()
        self.blob.delete.assert_called_once()


if __name__ == "__main__":
    unittest.main()
