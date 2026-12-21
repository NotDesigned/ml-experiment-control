"""Only a complete matching attempt may replace the checks on main."""
import io
import json
import unittest
import zipfile

from tools import ci_evidence as ci


class Verification(unittest.TestCase):
    def setUp(self):
        self.tree = "a" * 40
        self.sha = "b" * 40
        self.jobs = [{"name": name, "conclusion": "success"} for name in ci.REQUIRED]
        self.repo = "example/project"

    def read(self, path):
        prefix = f"repos/{self.repo}/"
        self.assertTrue(path.startswith(prefix))
        path = path[len(prefix):]
        if path == "actions/artifacts/11/zip":
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as package:
                package.writestr("tested-tree.json", json.dumps(dict(
                    repository=self.repo, tree=self.tree, run_id="7", run_attempt="2", sha=self.sha)))
            return data.getvalue()
        return json.dumps({
            "actions/runs/9": dict(workflow_id=14),
            f"commits/{self.sha}/pulls?per_page=30": [dict(
                merged_at="today", merge_commit_sha=self.sha, base=dict(ref="main"), head=dict(sha=self.sha))],
            f"actions/workflows/14/runs?event=pull_request&head_sha={self.sha}&per_page=10":
                dict(workflow_runs=[dict(id=7, workflow_id=14, status="completed", conclusion="success",
                     event="pull_request", head_sha=self.sha, head_repository=dict(full_name=self.repo),
                     run_attempt=2, html_url="verified")]),
            "actions/runs/7/attempts/2/jobs?per_page=100": dict(total_count=len(self.jobs), jobs=self.jobs),
            "actions/runs/7/artifacts?per_page=100": dict(artifacts=[dict(
                name="quality-evidence-2", expired=False, size_in_bytes=500, id=11)]),
            f"git/commits/{self.sha}": dict(tree=dict(sha=self.tree)),
        }[path])

    def reuse(self, tree=None):
        return ci.reusable(self.repo, self.sha, "9", tree or self.tree, self.read)

    def test_exact_tree_with_all_checks(self):
        self.assertEqual(self.reuse(), "verified")
        self.assertIsNone(self.reuse("c" * 40))

    def test_requires_one_successful_formal_check(self):
        job = next(j for j in self.jobs if j["name"] == "formal-models")
        for result in ("skipped", "failure", "cancelled"):
            job["conclusion"] = result
            self.assertIsNone(self.reuse())
        job["conclusion"] = "success"
        self.jobs.append(job.copy())
        self.assertIsNone(self.reuse())
        self.jobs.pop()
        self.jobs.remove(job)
        self.assertIsNone(self.reuse())

    def test_incomplete_platform_coverage_is_not_reused(self):
        targets = [j for j in self.jobs if j["name"].startswith("client-platforms (")]
        self.assertEqual(len(targets), 2)
        for job in targets:
            for result in ("skipped", "failure", "cancelled"):
                job["conclusion"] = result
                self.assertIsNone(self.reuse())
            job["conclusion"] = "success"
        self.jobs.remove(targets[0])
        self.assertIsNone(self.reuse())
