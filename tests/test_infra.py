"""Run manifest, test-split guard, participant-only loading."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from nesyprom.data.daic_woz import load_daic_woz
from nesyprom.manifest import (
    build_manifest,
    config_hash,
    git_commit,
    prompt_hash,
    split_hash,
)
from nesyprom.spec import load_protocol
from nesyprom.splits import canonical_session_id, guard_test_split

from .fakes import source_profile

REPO = Path(__file__).resolve().parents[1]
PHQ = load_protocol("phq8")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgsign=false", *args],
        check=True,
        capture_output=True,
    )  # fmt: skip


class ManifestTests(unittest.TestCase):
    def test_config_hash_is_stable_across_key_order(self) -> None:
        a = {"protocol": "phq8", "pipeline": {"seed": 0, "recheck": True}}
        b = {"pipeline": {"recheck": True, "seed": 0}, "protocol": "phq8"}
        self.assertEqual(config_hash(a), config_hash(b))
        self.assertNotEqual(config_hash(a), config_hash({**a, "protocol": "other"}))

    def test_prompt_hash_changes_when_prompt_text_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "src/nesyprom/prompts").mkdir(parents=True)
            (repo / "configs/protocols").mkdir(parents=True)
            (repo / "configs/sources").mkdir(parents=True)
            (repo / "configs/protocols/p.json").write_text("{}", encoding="utf-8")
            (repo / "configs/sources/s.json").write_text("{}", encoding="utf-8")
            prompt = repo / "src/nesyprom/prompts/draft.py"
            prompt.write_text("SYSTEM = 'rate it'\n", encoding="utf-8")
            config = {"protocol": "p", "source": "s"}
            before = prompt_hash(config, repo=repo)
            self.assertEqual(before, prompt_hash(config, repo=repo))
            prompt.write_text("SYSTEM = 'rate it carefully'\n", encoding="utf-8")
            self.assertNotEqual(before, prompt_hash(config, repo=repo))

    def test_split_hash_ignores_id_order(self) -> None:
        self.assertEqual(
            split_hash(["302", "300", "301"]), split_hash(["300", "301", "302"])
        )
        self.assertNotEqual(split_hash(["300"]), split_hash(["300", "301"]))

    @unittest.skipUnless(shutil.which("git"), "git not installed")
    def test_manifest_records_git_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q")
            tracked = repo / "a.txt"
            tracked.write_text("one", encoding="utf-8")
            _git(repo, "add", "a.txt")
            _git(repo, "commit", "-q", "-m", "init")
            sha, dirty = git_commit(repo)
            self.assertEqual(len(sha), 40)
            self.assertIs(dirty, False)
            (repo / "untracked.txt").write_text("x", encoding="utf-8")
            self.assertIs(git_commit(repo)[1], False)  # untracked files are ignored
            tracked.write_text("two", encoding="utf-8")
            self.assertEqual(git_commit(repo), (sha, True))
        manifest = build_manifest(
            {"protocol": "phq8", "source": "daic_woz_local_question"},
            model_id="scripted:x",
            split="dev",
            record_ids=["301", "300"],
            repo=REPO,
        )
        self.assertEqual(manifest["n_records"], 2)
        self.assertEqual(manifest["split_hash"], split_hash(["300", "301"]))
        self.assertEqual(manifest["model_id"], "scripted:x")
        for key in (
            "config_hash",
            "prompt_hash",
            "git_commit",
            "dirty",
            "python",
            "timestamp_utc",
        ):
            self.assertIn(key, manifest)

    def test_git_state_is_unknown_without_git_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope"
            self.assertEqual(git_commit(missing), ("unknown", None))


class SplitGuardTests(unittest.TestCase):
    def test_canonical_session_id_strips_suffixes(self) -> None:
        for raw in ("302", "302_P", "P302", "302_TRANSCRIPT.csv"):
            self.assertEqual(canonical_session_id(raw), "302")
        for raw in ("s_123_9", "subject", "3020"):
            with self.assertRaises(ValueError):
                canonical_session_id(raw)

    def test_test_split_requires_final_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "results" / "test_access.jsonl"
            for split in ("test", "edaic_test"):
                with self.assertRaises(PermissionError):
                    guard_test_split(split, final=False, log_path=log, manifest={})
            guard_test_split("dev", final=False, log_path=log, manifest={})
            self.assertFalse(log.exists())

    def test_final_test_access_is_logged(self) -> None:
        manifest = {"config_hash": "abc", "git_commit": "deadbeef"}
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "results" / "test_access.jsonl"
            guard_test_split("test", final=True, log_path=log, manifest=manifest)
            guard_test_split("test", final=True, log_path=log, manifest=manifest)
            rows = [
                json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["split"], "test")
        self.assertEqual(rows[0]["config_hash"], "abc")
        self.assertEqual(rows[0]["git_commit"], "deadbeef")
        self.assertIn("timestamp_utc", rows[0])


class ParticipantOnlyLoaderTests(unittest.TestCase):
    def _load(self, source_name: str | None) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "999_TRANSCRIPT.csv").write_text(
                "start_time\tstop_time\tspeaker\tvalue\n"
                "1\t2\tEllie\thow have you been sleeping\n"
                "3\t4\tParticipant\tnot so well\n",
                encoding="utf-8",
            )
            (root / "labels.csv").write_text(
                "Participant_ID,Gender\n999,female\n", encoding="utf-8"
            )
            source = source_profile(source_name) if source_name else None
            (record,) = load_daic_woz(
                PHQ,
                transcripts_dir=root,
                labels_csv=root / "labels.csv",
                split="dev",
                source=source,
            )
        return [s.context for s in record.segments]

    def test_participant_only_profile_has_no_interviewer_text_in_segments(self) -> None:
        self.assertEqual(self._load("daic_woz_participant_only"), [""])

    def test_context_kept_when_profile_requests_it(self) -> None:
        self.assertEqual(self._load("daic_woz"), ["how have you been sleeping"])
        self.assertEqual(self._load(None), ["how have you been sleeping"])


if __name__ == "__main__":
    unittest.main()
