# API worker shutdown with live realtime sessions

A CPU instance of vLLM served the official Qwen3-ASR-0.6B model with two native API processes on 3 December 2026. Three WebSockets connected to the public `/v1/realtime` route. Each returned `session.created`. The application exposed its own connection metrics through `/metrics`. Per-process Prometheus files identified which worker owned each live session.

## Metrics cleanup

Two connections belonged to the API worker selected for SIGTERM. One belonged to the other worker. With stock vLLM, disconnect handling reduced the exiting worker's gauge to zero and retained its live gauge file. [PR #61750](https://github.com/vllm-project/vllm/pull/61750) removed that file. Both versions retained the peer's active gauge of one and the cumulative counter of three. The peer answered a ping, accepted a fourth connection and reported total four after every connection closed.

## Process supervision

Both runs then lost the surviving worker. The supervisor interpreted the exiting child's pending exit status as a failure and recorded `died with exit code None`. The tests sent SIGTERM to one child. The parent later requested shutdown for the other and returned status 1.

A separate [candidate supervisor change](https://github.com/bojiang-li/vllm/commit/6b8b342d1fb7e81707e4d37a10f17dc7c4b58db4) joins the child after its sentinel becomes readable and then reads the exit status. With this change and the metrics PR applied, the remaining API worker stayed healthy, served the metrics route after ten seconds and transcribed a 1.1-second spoken sample as “One, two, three.” It returned HTTP 200 on `/v1/audio/transcriptions`. After the test deliberately sent SIGKILL to that remaining isolated worker, the supervisor reported its actual negative-nine status and exited with status 1.

## Environment and checks

The tests used the official ARM64 CPU nightly in an isolated container on a DGX Spark with four CPU cores. The process manager and Prometheus provider in that image matched main commit `f0f2effc1143` byte for byte. All three trials used two native Python API processes, an explicit shared Prometheus directory, and a real speech model configured with `--hf-overrides '{"architectures":["Qwen3ASRRealtimeGeneration"]}'`. No application middleware, metrics, or HTTP handlers were added. The tested signal was SIGTERM to one serving process. The audio fixture was synthesized to say “One two three.”

The two new process manager cases failed on main. The complete modified process manager test file passed all 34 cases on the candidate. The focused tests model the timing between sentinel readiness and a waitable status deterministically. The serving runs exercised it in real processes.

[results.json](results.json) contains each transition, the two API PIDs, the application metrics and the terminal supervisor messages. Run `python3 check_evidence.py` to check this recording.
