"""Verify the recorded measurements and supervisor outcomes with the standard library."""
import json
from pathlib import Path

data = json.loads(Path(__file__).with_name("results.json").read_text())
active = "vllm:websocket_connections_active"
total = "vllm:websocket_connections_total"
for mode in ("stock", "candidate", "manager"):
    run = data[mode]
    events = {row["event"]: row for row in run["events"]}
    before, after, final = (events[name] for name in ("before", "after_exit", "peer_new_session_and_release"))
    target, peer = str(before["target_pid"]), str(before["peer_pid"])
    assert before["mmap"]["gauges"] == {target: 2, peer: 1}
    assert before["prometheus"][active] == 3
    assert after["prometheus"][active] == 1
    assert after["target_absent"] and after["peer_native_websocket_pong"] and after["peer_alive"]
    assert before["prometheus"][total] == after["prometheus"][total]
    assert before["mmap"]["counters"] == after["mmap"]["counters"]
    assert final["reopened_was_accepted"] and final["peer_alive"]
    assert final["prometheus"][active] == 0 and final["prometheus"][total] == before["prometheus"][total] + 1
    assert after["mmap"]["gauges"] == ({target: 0, peer: 1} if mode == "stock" else {peer: 1})
    if mode == "manager":
        assert events["supervisor_kept_peer"]["peer_alive"]
        assert events["peer_transcription"]["status"] == 200
        assert json.loads(events["peer_transcription"]["body"])["text"] == "One, two, three."
        assert f"(PID: {peer}) died with exit code -9" in run["supervisor_message"]
    else:
        assert f"(PID: {target}) died with exit code None" in run["supervisor_message"]
    assert run["container_exit"] == 1 and "verified" in events
assert data["unit_baseline"].startswith("2 failed, 32 deselected")
assert data["unit_candidate"].startswith("34 passed")
print("Verified both metric lifecycles, two false supervisor failures, the surviving transcription, and the real nonzero exit.")
