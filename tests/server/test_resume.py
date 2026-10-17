"""Resume dispatch preserves the explicitly selected validation fraction."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SERVER = Path(__file__).resolve().parents[2] / "scripts" / "server"


class ResumeTests(unittest.TestCase):
    def run_resume(self, runs: str, *args: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            server = root / "scripts" / "server"
            server.mkdir(parents=True)
            script = server / "00_resume.sh"
            script.write_text((SERVER / script.name).read_text())
            (server / "runs.txt").write_text(runs)
            for name in ("conda/bin/conda", "conda/bin/tmux", "vllm/bin/vllm",
                         "vo/bin/validation-overfitting", "template.jinja"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                path.chmod(0o755)
            (server / "common.sh").write_text("""
REPO="$RESUME_TEST_ROOT"
CONFIG=configs/experiment.yaml
MODEL_NAME=qwen
RUNS_FILE="$REPO/scripts/server/runs.txt"
CONDA_HOME="$REPO/conda"
TMUX_BIN="$CONDA_HOME/bin/tmux"
VLLM_PREFIX="$REPO/vllm"
VO_VENV="$REPO/vo"
TEMPLATE="$REPO/template.jinja"
PORT=8000
vllm_ready() { return 0; }
run_window_name() { printf 'run_%s_%s_seed%s_val%s\\n' "$@"; }
run_is_alive() { return 1; }
start_run() { printf 'START'; printf ' <%s>' "$@"; printf '\\n'; }
""")
            return subprocess.run(
                ["bash", str(script), *args], cwd=root,
                env={**os.environ, "RESUME_TEST_ROOT": temp, "DRY_RUN": "1"},
                capture_output=True, text=True, check=False,
            )

    def test_default_resume_list_selects_quarter_validation(self):
        result = self.run_resume((SERVER / "runs.txt").read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("START <qwen> <harp> <0> <0.25>", result.stdout)
        self.assertIn("validation_fraction=0.25", result.stdout)
        self.assertNotIn("validation_fraction=1.0", result.stdout)

    def test_explicit_selection_overrides_list_and_preserves_extension(self):
        result = self.run_resume("qwen harp 0 1.0\n", "harp", "0", "0.25", "--extend-epochs", "10")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("START <qwen> <harp> <0> <0.25> <--extend-epochs> <10>", result.stdout)
        self.assertNotIn("START <qwen> <harp> <0> <1.0>", result.stdout)

    def test_list_preserves_each_fraction_and_final_line_without_newline(self):
        result = self.run_resume("# model dataset seed fraction\nqwen harp 0 0.25\nqwen harp 1 0.5 --extend-epochs 10")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("START <qwen> <harp> <0> <0.25>", result.stdout)
        self.assertIn("START <qwen> <harp> <1> <0.5> <--extend-epochs> <10>", result.stdout)
        self.assertIn("Done: 2 run(s) started", result.stdout)

    def test_partial_override_requires_explicit_fraction(self):
        result = self.run_resume("qwen harp 0 1.0\n", "harp", "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("validation_fraction", result.stderr)
        self.assertNotIn("START", result.stdout)

    def test_incomplete_list_entry_does_not_default_to_full_validation(self):
        result = self.run_resume("qwen harp 0\n")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid resume entry", result.stderr)
        self.assertNotIn("START", result.stdout)


if __name__ == "__main__":
    unittest.main()
