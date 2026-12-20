from personal_llm_benchmark import __version__
from personal_llm_benchmark.cli import main


def test_version_is_set():
    assert __version__ == "0.1.0"


def test_cli_runs_with_no_arguments():
    assert main([]) == 0
