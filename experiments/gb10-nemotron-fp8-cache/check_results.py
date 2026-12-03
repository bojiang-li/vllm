"""Check that the per-request numbers reproduce the summary using only Python."""
import json
from pathlib import Path
import statistics

data = json.loads(Path(__file__).with_name("results.json").read_text())
assert data["hardware"]["compute_capability"] == "12.1"
assert data["model"]["shards"] == 52
assert set(data["trials"]) == {
    "current-cold",
    "current-warm",
    "current-legacy",
    "historical-fast",
}
baseline = data["trials"]["historical-fast"]["single"]["summary"]["decode_tok_s"]["median"]
for name, trial in data["trials"].items():
    rows = trial["single"]["runs"]
    assert len(rows) == 5
    assert all(row["completion_tokens"] == 512 and row["finish_reason"] == "length" for row in rows)
    assert all(abs(row["decode_tok_s"] - 511 / row["decode_s"]) < 1e-7 for row in rows)
    median = statistics.median(row["decode_tok_s"] for row in rows)
    assert abs(median - trial["single"]["summary"]["decode_tok_s"]["median"]) < 1e-7
    assert trial["concurrent"]["concurrency"] == 8
    assert abs(trial["concurrent"]["aggregate_decode_tokens_per_s"] - 1024 / trial["concurrent"]["elapsed"]) < 1e-7
    assert trial["profile_request"]["completion_tokens"] == 32
    assert trial["profile"]["cuda_events"] == sum(row[0] for row in trial["profile"]["families"].values())
    assert not trial["single"]["warnings"]
    print(f"{name:<16} {median:5.2f} tok/s, {(median / baseline - 1):+.1%} vs v0.28.0")
managed = data["managed_shapes"]
assert data["managed_entries_written_before_warm"] == len(managed)
winners = {row["m"]: row["runner"] for row in managed if row["k"] == 2688 and row["n"] == 10304}
assert all(winners[m] == "CudnnFp8GemmRunner" for m in (1, 2, 4, 8, 16))
print(f"{len(managed)} saved FP8 shapes, all present before the managed-cache restart")
