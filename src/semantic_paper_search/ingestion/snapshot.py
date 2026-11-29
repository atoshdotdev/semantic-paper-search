import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DATASET_URL = "https://www.kaggle.com/datasets/Cornell-University/arxiv"
DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/Cornell-University/arxiv"
)
SNAPSHOT_MEMBER = "arxiv-metadata-oai-snapshot.json"
CHUNK_SIZE = 1024 * 1024


def prepare_snapshot(directory: Path, version: int) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / f"arxiv-v{version}.zip"
    snapshot = directory / f"arxiv-v{version}.jsonl"
    manifest = directory / f"arxiv-v{version}.provenance.json"
    url = f"{DOWNLOAD_URL}?datasetVersionNumber={version}"

    if archive.exists() and snapshot.exists() and manifest.exists():
        return json.loads(manifest.read_text())

    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=CHUNK_SIZE)
        with ZipFile(partial) as source:
            source.getinfo(SNAPSHOT_MEMBER)
        partial.replace(archive)

    with archive.open("rb") as source:
        archive_hash = hashlib.file_digest(source, "sha256").hexdigest()

    partial = snapshot.with_suffix(".jsonl.part")
    snapshot_hash = hashlib.sha256()
    with (
        ZipFile(archive) as source,
        source.open(SNAPSHOT_MEMBER) as records,
        partial.open("wb") as output,
    ):
        while chunk := records.read(CHUNK_SIZE):
            snapshot_hash.update(chunk)
            output.write(chunk)
    partial.replace(snapshot)

    provenance = {
        "dataset": DATASET_URL,
        "version": version,
        "download_url": url,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": archive_hash,
        "snapshot": snapshot.name,
        "snapshot_bytes": snapshot.stat().st_size,
        "snapshot_sha256": snapshot_hash.hexdigest(),
    }
    partial_manifest = manifest.with_suffix(".json.part")
    partial_manifest.write_text(json.dumps(provenance, indent=2) + "\n")
    partial_manifest.replace(manifest)
    return provenance
