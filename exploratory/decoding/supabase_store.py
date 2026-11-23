"""Store post hoc decoding artifacts (activations, probe scores) in Supabase (DRAFT).

Generation runs started with `run_experiment.py --reporting true` already put their
conversations in Supabase (tables experiment_runs, conversations, conversation_turns).
This module links post hoc files to those rows:

  - find_run_id(run_dir): the Supabase run that holds this local run's conversations,
    found by matching transcript text (the reporter does not write its run id locally),
    cached in <run>/supabase_run_id.txt.
  - conversation_id(run_id, record): the same uuid5 the reporter uses.
  - upload(...): put one file in the experiment-artifacts bucket at
    <run_id>/<conversation_id>/<file name>, index it in experiment_artifacts, download it
    again and compare the sha256 before reporting success.
  - uploaded_paths(run_id, artifact_type): storage paths already uploaded (for skipping).

CLI:
  uv run --no-sync python exploratory/decoding/supabase_store.py find --run runs/NAME
  uv run --no-sync python exploratory/decoding/supabase_store.py list --run runs/NAME
  uv run --no-sync python exploratory/decoding/supabase_store.py download --run runs/NAME --type activations_reply_eot --out runs/NAME/activations
"""

import json
import hashlib
import argparse
from belief_revision.persistence import create_reporting_client
from pathlib import Path
from uuid import UUID, uuid5

BUCKET = "experiment-artifacts"
RUN_ID_FILE = "supabase_run_id.txt"
PAGE = 1000

_client = None


def client():
    """One shared server-side client (the supabase client is thread-safe for these calls)."""

    global _client
    if _client is None:
        _client = create_reporting_client()
    return _client


def conversation_id(run_id: str, record: dict[str, object]) -> str:
    """Same id as SupabaseReporter.save_conversations."""

    return str(uuid5(UUID(run_id), f"{record['cell_id']}:{record['replicate_index']}"))


def _first_assistant_text(record: dict[str, object]) -> str:
    turns = [t for t in record["dialogue_history"] if t["speaker"] == "assistant"]
    return min(turns, key=lambda t: t["global_turn_index"])["text"]


def find_run_id(run_dir: Path, records: list[dict[str, object]] | None = None) -> str:
    """The Supabase run holding this local run's conversations (matched on transcript text)."""

    cached = run_dir / RUN_ID_FILE
    if cached.exists():
        return cached.read_text(encoding="utf-8").strip()
    if records is None:
        with (run_dir / "dialogues.jsonl").open(encoding="utf-8") as file:
            records = [json.loads(line) for line in file if line.strip()][:1]
    record = records[0]
    text = _first_assistant_text(record)
    candidates = client().table("conversations").select("id, run_id").eq("cell_id", record["cell_id"]).eq("replicate_index", record["replicate_index"]).execute().data
    matches = set()
    for row in candidates:
        turns = client().table("conversation_turns").select("global_turn_index, text").eq("conversation_id", row["id"]).eq("speaker", "assistant").order("global_turn_index").limit(1).execute().data
        if turns and turns[0]["text"] == text:
            matches.add(row["run_id"])
    if len(matches) != 1:
        raise RuntimeError(f"expected one Supabase run matching {run_dir}, found {len(matches)}; was it generated with --reporting true?")
    run_id = matches.pop()
    cached.write_text(run_id, encoding="utf-8")
    return run_id


def uploaded_paths(run_id: str, artifact_type: str) -> set[str]:
    """Storage paths of this run's artifacts of one type."""

    paths, start = set(), 0
    while True:
        rows = client().table("experiment_artifacts").select("storage_path").eq("artifact_type", artifact_type).like("storage_path", f"{run_id}/%").range(start, start + PAGE - 1).execute().data
        paths |= {row["storage_path"] for row in rows}
        if len(rows) < PAGE:
            return paths
        start += PAGE


def storage_path(run_id: str, record: dict[str, object], name: str) -> str:
    return f"{run_id}/{conversation_id(run_id, record)}/{name}"


def upload(run_id: str, record: dict[str, object], local_path: Path, name: str, artifact_type: str, metadata: dict[str, object], model_id: str | None = None) -> str:
    """Upload one file, index it, and verify the stored bytes; returns the storage path."""

    data = local_path.read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    conv_id = conversation_id(run_id, record)
    path = f"{run_id}/{conv_id}/{name}"
    bucket = client().storage.from_(BUCKET)
    bucket.upload(path=path, file=data, file_options={"content-type": "application/octet-stream", "upsert": "true"})
    if hashlib.sha256(bucket.download(path)).hexdigest() != checksum:
        raise RuntimeError(f"checksum mismatch after upload: {path}")
    client().table("experiment_artifacts").upsert(
        {
            "id": str(uuid5(UUID(conv_id), path)),
            "conversation_id": conv_id,
            "artifact_type": artifact_type,
            "storage_bucket": BUCKET,
            "storage_path": path,
            "model_id": model_id,
            "checksum": checksum,
            "metadata": metadata,
        },
        on_conflict="id",
    ).execute()
    return path


def download(run_id: str, artifact_type: str, out_dir: Path) -> int:
    """Download every artifact of one type, named by the cell and replicate in its metadata."""

    out_dir.mkdir(parents=True, exist_ok=True)
    bucket = client().storage.from_(BUCKET)
    count, start = 0, 0
    while True:
        rows = client().table("experiment_artifacts").select("storage_path, checksum, metadata").eq("artifact_type", artifact_type).like("storage_path", f"{run_id}/%").range(start, start + PAGE - 1).execute().data
        for row in rows:
            meta = row["metadata"]
            target = out_dir / f"{meta['cell_id']}__rep{meta['replicate_index']}.pt"
            if target.exists():
                continue
            data = bucket.download(row["storage_path"])
            if hashlib.sha256(data).hexdigest() != row["checksum"]:
                raise RuntimeError(f"checksum mismatch: {row['storage_path']}")
            target.write_bytes(data)
            count += 1
        if len(rows) < PAGE:
            return count
        start += PAGE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("find", "list", "download"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--type", default=None, help="artifact_type (list, download)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    run_id = find_run_id(args.run)
    if args.command == "find":
        print(run_id)
    elif args.command == "list":
        for artifact_type in [args.type] if args.type else ("activations_reply_eot", "endorsement_probe_AB"):
            print(artifact_type, len(uploaded_paths(run_id, artifact_type)))
    else:
        print(f"downloaded {download(run_id, args.type, args.out)} files")


if __name__ == "__main__":
    main()
