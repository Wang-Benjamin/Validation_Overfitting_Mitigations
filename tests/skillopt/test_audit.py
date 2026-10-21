import json
from pathlib import Path

from validation_overfitting.cli import build_parser
from validation_overfitting.skillopt.audit import audit_path


def snapshot(path):
    return {str(item.relative_to(path)): item.read_bytes() for item in path.rglob("*") if item.is_file()}


def test_file_audit_preserves_bytes_and_reports_all_controls(tmp_path, capsys):
    path = tmp_path / "skill.md"
    original = b"Use \x08oxed{A}\nnext \rwrong\tend"
    path.write_bytes(original)
    args = build_parser().parse_args(["skillopt", "audit", "--path", str(path)])
    assert args.func(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert [issue["code_point"] for issue in report["issues"]] == ["U+0008", "U+000D", "U+0009"]
    assert path.read_bytes() == original


def test_clean_and_unreadable_audit_exit_codes(tmp_path):
    path = tmp_path / "clean.md"
    path.write_bytes(b"Use \\boxed{A}.\r\nNext line.\n")
    assert audit_path(path)["exit_code"] == 0
    assert audit_path(tmp_path / "missing.md")["exit_code"] == 1
    path.write_bytes(b"\xff")
    assert audit_path(path)["exit_code"] == 1
    assert audit_path(tmp_path)["exit_code"] == 1


def test_run_audit_separates_invalid_archives_and_raw_target_answers(tmp_path):
    def write(relative, data):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    write("config.json", {"engine": "skillopt", "protocol": "harp_skillopt_v2_epoch_end"})
    write("calls/ab/optimizer.json", {"role": "optimizer", "response": {"choices": [{
        "message": {"content": json.dumps({"patch": {"edits": [{"content": "\boxed{A}"}]}})}
    }]}})
    write("calls/cd/target.json", {"role": "target", "response": {"choices": [{
        "message": {"content": "raw\banswer"}
    }]}})
    write("calls/invalid/key/000001.json", {"response": "malformed\b"})
    write("native/steps/step_0001/patches/invalid/old.json", {"content": "old\b"})
    write("native/meta_skill/epoch_02/meta_skill_result.json", {"meta_skill_content": "bad\t"})
    write("metrics/events.jsonl", {})
    # Events are JSONL objects; this empty event is harmless for summary reads.
    before = snapshot(tmp_path)
    report = audit_path(tmp_path)
    assert report["exit_code"] == 2
    assert len(report["issues"]) == 2
    assert report["archived_invalid_attempts"] == report["archived_invalid_patches"] == 1
    assert report["protocol"] == "harp_skillopt_v2_epoch_end"
    assert report["proposal_statistics"]["all"]["updates"] == 0
    assert snapshot(tmp_path) == before


def test_malformed_active_json_is_an_inspection_failure(tmp_path):
    (tmp_path / "config.json").write_text('{"engine":"skillopt"}')
    path = tmp_path / "native" / "runtime_state.json"
    path.parent.mkdir()
    path.write_text('{"broken":')
    report = audit_path(tmp_path)
    assert report["exit_code"] == 1
    assert report["inspection_errors"][0]["path"] == str(path)
