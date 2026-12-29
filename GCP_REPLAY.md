# Boxer GCP replay

This repository's `feature/integration` work adds the Bond input adapter: a
timestamped MP4, aligned binary PLY, registered poses and ARKit camera
intrinsics. The isolated GCP worker preserves that interface and produces
`spatiallm_bboxes.txt` plus diagnostic CSVs. It does not publish callbacks or
change production routing.

The request is version 1 and uses one random lowercase hexadecimal job ID. Its
four objects must be exactly:

- `inputs/<job>/video.mp4`
- `inputs/<job>/aligned.ply`
- `inputs/<job>/output_poses_registered.txt`
- `inputs/<job>/arkit_poses.json`

Submit `requests/<job>.json` only after all inputs exist. Results are written
under `outputs/<job>/` and the terminal envelope is `results/<job>.json`.
Read artifact paths from that envelope. A recovered attempt writes under
`outputs/<job>/<claim-generation>/` so files from a partial upload cannot
block a retry or become part of a later attempt.

The worker accepts Pub/Sub delivery through `BOXER_REPLAY_SUBSCRIPTION` and
otherwise polls the isolated bucket. A live claim keeps its request eligible
for redelivery. When the execution deadline and five-minute publication grace
expire, a worker can replace the claim only if its generation still matches.
Older claims with only `claimedAt` allow up to an hour of execution, capped by
the request deadline, plus the same grace period.

Completion replaces the owned claim with the outcome before publishing the
terminal envelope. If publication is interrupted, redelivery can finish it
without running inference again. Invalid requests are logged and skipped.
Storage errors and unexpected child exits leave the request available for retry.
The worker releases the claim it owns so a redelivery can continue immediately.
An expired deadline or an explicit input validation failure produces a terminal
result. Use a new ID for a new request and keep all inputs immutable for the life
of a job.

The image pins public model revision
`bfba91291fb3f137c18eb6e45362eeda827eac7b` and verifies SHA-256 for all three
checkpoints during the build. No Hugging Face credential is present in the
image or runtime.

The code and model card declare CC BY-NC 4.0. A technical validation deployment
does not establish permission for commercial production use. Obtain the
company's license approval or separate permission from Meta before routing
commercial traffic.
