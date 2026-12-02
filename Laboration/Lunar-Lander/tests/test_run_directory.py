import json

import pytest

from lunar_lander.run_directory import CsvLog, RunDirectory


def test_create_at_writes_config_and_never_reuses_a_folder(tmp_path):
    run = RunDirectory.create_at(str(tmp_path), "a", {"training": {"seed": 3}})
    assert json.loads((run.path / "config.json").read_text()) == {"training": {"seed": 3}}
    with pytest.raises(FileExistsError):
        RunDirectory.create_at(str(tmp_path), "a", {})


def test_empty_name_gives_a_timestamped_folder(tmp_path):
    run = RunDirectory.create_at(str(tmp_path), "", {})
    assert run.path.parent == tmp_path and run.path.name


def test_open_existing_rejects_a_folder_that_is_not_a_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunDirectory.open_existing(tmp_path)


def test_csv_log_creates_the_file_at_the_first_row_and_writes_the_header_once(tmp_path):
    log = CsvLog(tmp_path / "log.csv", ["a", "b"])
    assert not log.path.exists()
    log.append(a=1, b=2)
    log.append(a=3, b=4)
    assert log.path.read_text().splitlines() == ["a,b", "1,2", "3,4"]


def test_summary_is_written_as_json(tmp_path):
    run = RunDirectory.create_at(str(tmp_path), "s", {})
    run.write_summary({"env_steps": 5})
    assert json.loads((run.path / "summary.json").read_text()) == {"env_steps": 5}
