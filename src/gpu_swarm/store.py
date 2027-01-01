"""Shared state for the swarm, with compare-and-swap commits.

Every write names the revision it was based on (``parent_rev``). If anyone
else committed in between, the write fails with :class:`Conflict` and the
caller re-reads and retries. On the Hugging Face Hub this is
``HfApi.create_commit(parent_commit=...)``; locally it is a lock file plus a
revision counter, which is what the tests and CPU smoke runs use.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

STATE_FILE = "swarm.json"


class Conflict(Exception):
    """Someone else committed since the revision we read."""


@dataclass
class Snapshot:
    state: dict
    rev: str | None
    files: set[str] = field(default_factory=set)


class Store:
    def read(self) -> Snapshot: ...

    def download(self, paths: list[str], rev: str, strict: bool = True) -> dict[str, str]:
        """Fetch repo files at ``rev``; returns {repo_path: local_path}."""
        ...

    def commit(self, state: dict, parent_rev: str | None, files: dict[str, str] | None = None,
               message: str = "") -> str:
        """Write state (+ files {repo_path: local_path}) atomically. Returns the new rev."""
        ...

    def put_files(self, files: dict[str, str], message: str = "") -> str | None:
        """Upload files without changing the state file (logs, artifacts). Not a CAS commit."""
        ...

    def commits(self, limit: int = 20) -> list[dict]:
        """Most recent commits, newest first: [{id, title, date}]."""
        ...

    @property
    def url(self) -> str: ...


def open_store(target: str, token: str | None = None, state_file: str = STATE_FILE) -> Store:
    """``file:///abs/dir`` -> LocalStore, anything else -> HubStore(repo_id)."""
    if target.startswith("file://"):
        return LocalStore(target[len("file://"):], state_file=state_file)
    if target.startswith("/") or target.startswith("./"):
        return LocalStore(target, state_file=state_file)
    return HubStore(target, token=token, state_file=state_file)


class LocalStore(Store):
    def __init__(self, root: str, state_file: str = STATE_FILE):
        self.state_file = state_file
        self.root = Path(root)
        (self.root / "tree").mkdir(parents=True, exist_ok=True)
        self._lock_path = self.root / ".lock"

    @property
    def url(self) -> str:
        return f"file://{self.root}"

    def _locked(self):
        f = open(self._lock_path, "a+")  # noqa: SIM115 - caller closes it; holding it is the lock
        fcntl.flock(f, fcntl.LOCK_EX)
        return f

    def _rev(self) -> str | None:
        p = self.root / "HEAD"
        return p.read_text().strip() if p.exists() else None

    def read(self) -> Snapshot:
        with self._locked():
            rev = self._rev()
            sp = self.root / "tree" / self.state_file
            state = json.loads(sp.read_text()) if sp.exists() else {}
            files = {str(p.relative_to(self.root / "tree")) for p in (self.root / "tree").rglob("*") if p.is_file()}
            return Snapshot(state, rev, files)

    def download(self, paths, rev, strict: bool = True):
        with self._locked():
            if strict and self._rev() != rev:
                raise Conflict(f"local store moved past {rev}")
            out_dir = Path(tempfile.mkdtemp(prefix="gpu-swarm-dl-"))
            out = {}
            for p in paths:
                dst = out_dir / p
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.root / "tree" / p, dst)
                out[p] = str(dst)
            return out

    def _copy_in(self, files):
        for repo_path, local in (files or {}).items():
            rel = Path(repo_path)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"bad repo path: {repo_path}")
            dst = self.root / "tree" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(local, tmp)
            os.replace(tmp, dst)

    def commit(self, state, parent_rev, files=None, message=""):
        with self._locked():
            if self._rev() != parent_rev:
                raise Conflict(f"expected {parent_rev}, store is at {self._rev()}")
            self._copy_in(files)
            (self.root / "tree" / self.state_file).write_text(json.dumps(state, indent=2))
            new = str(int(parent_rev or 0) + 1)
            (self.root / "HEAD").write_text(new)
            with open(self.root / "log.txt", "a") as log:
                log.write(f"{new}\t{message}\n")
            return new

    def put_files(self, files, message=""):
        with self._locked():
            self._copy_in(files)
            with open(self.root / "log.txt", "a") as log:
                log.write(f"-\t{message}\n")
            return self._rev()

    def commits(self, limit=20):
        p = self.root / "log.txt"
        if not p.exists():
            return []
        out = []
        for line in reversed(p.read_text().splitlines()[-limit:]):
            rev, _, title = line.partition("\t")
            out.append({"id": rev, "title": title, "date": None})
        return out


class HubStore(Store):
    def __init__(self, repo_id: str, token: str | None = None, private: bool = True, state_file: str = STATE_FILE):
        from huggingface_hub import HfApi

        self.state_file = state_file
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_TOKEN")
        self.api = HfApi(token=self.token)
        self.api.create_repo(repo_id, private=private, exist_ok=True)

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"

    def read(self) -> Snapshot:
        from huggingface_hub import hf_hub_download

        info = self.api.model_info(self.repo_id, files_metadata=False)
        files = {s.rfilename for s in (info.siblings or [])}
        state = {}
        if self.state_file in files:
            p = hf_hub_download(self.repo_id, self.state_file, revision=info.sha, token=self.token)
            state = json.loads(Path(p).read_text())
        return Snapshot(state, info.sha, files)

    def download(self, paths, rev, strict: bool = True):  # Hub keeps history: any rev is readable
        from huggingface_hub import hf_hub_download

        return {p: hf_hub_download(self.repo_id, p, revision=rev, token=self.token) for p in paths}

    def commit(self, state, parent_rev, files=None, message=""):
        from huggingface_hub import CommitOperationAdd
        from huggingface_hub.utils import HfHubHTTPError

        ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=lp) for rp, lp in (files or {}).items()]
        ops.append(CommitOperationAdd(path_in_repo=self.state_file,
                                      path_or_fileobj=json.dumps(state, indent=2).encode()))
        import random
        import time

        # Many workers commit to one repo. If another worker's commit landed first, that is a Conflict and the caller
        # re-reads and tries again. If one is still in progress (409), or the Hub is briefly unwell (429, 5xx),
        # wait a growing, random while and try the same commit again, instead of the worker dying.
        for attempt in range(8):
            try:
                info = self.api.create_commit(self.repo_id, ops, commit_message=message or "swarm update",
                                              parent_commit=parent_rev)
                return info.oid
            except HfHubHTTPError as e:
                head = self.api.model_info(self.repo_id).sha
                if head != parent_rev:
                    raise Conflict(f"hub moved from {parent_rev} to {head}") from e
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (409, 429, 500, 502, 503, 504) and attempt < 7:
                    time.sleep(min(30.0, 2.0 ** attempt) * (0.5 + random.random()))
                    continue
                raise

    def put_files(self, files, message=""):
        """Upload files without touching the state file. Retries on Hub contention."""
        import random
        import time

        from huggingface_hub import CommitOperationAdd
        from huggingface_hub.utils import HfHubHTTPError

        ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=lp) for rp, lp in (files or {}).items()]
        if not ops:
            return None
        for attempt in range(8):
            try:
                info = self.api.create_commit(self.repo_id, ops, commit_message=message or "update files")
                return info.oid
            except HfHubHTTPError as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (409, 429, 500, 502, 503, 504) and attempt < 7:
                    time.sleep(min(30.0, 2.0 ** attempt) * (0.5 + random.random()))
                    continue
                raise

    def commits(self, limit=20):
        try:
            cs = self.api.list_repo_commits(self.repo_id, repo_type="model")
        except Exception:  # noqa: BLE001 - audit should still work without the history call
            return []
        out = []
        for c in cs[:limit]:
            out.append({"id": getattr(c, "commit_id", getattr(c, "id", "")),
                        "title": getattr(c, "title", getattr(c, "message", "")),
                        "date": str(getattr(c, "created_at", "")) or None})
        return out
