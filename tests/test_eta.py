import json

from personal_llm_benchmark.eta import (
    TIMINGS_FILE_NAME,
    Eta,
    format_duration,
    load_timings,
    save_timings,
)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_format_duration():
    assert format_duration(0) == "0s"
    assert format_duration(59.2) == "1m 00s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3 * 3600 + 7 * 60) == "3h 07m"


def test_estimate_uses_measured_speed_and_prior_for_later_stage():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 4)
    eta.add_stage("judge", "judge-x", 8, prior_s=2.0)
    eta.start("answer", 4)
    clock.now += 30
    eta.finish_call("answer")
    # 3 answers left at 30 s each, then 8 judge calls at 2 s each.
    assert eta.remaining_s() == (90 + 16, [])
    assert eta.describe() == "~1m 46s left"


def test_unknown_judge_speed_is_named():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 2)
    eta.add_stage("judge", "judge-x", 2)
    assert eta.describe() == "time left unknown until answer and judge starts"
    eta.start("answer", 2)
    clock.now += 10
    eta.finish_call("answer")
    assert eta.describe() == "~10s left + judge (speed not known yet)"


def test_start_corrects_the_planned_count():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("judge", "judge-x", 10, prior_s=1.0)
    eta.start("judge", 2)
    assert eta.remaining_s() == (2.0, [])


def test_timings_round_trip_and_skip_failed_stages(tmp_path):
    clock = Clock()
    eta = Eta(clock)
    eta.start("answer", 2)
    eta.add_stage("judge", "judge-x", 1)
    clock.now += 8
    eta.finish_call("answer")
    eta.finish_call("answer")
    eta.start("judge", 1)
    eta.finish_call("judge", ok=False)
    save_timings(tmp_path, eta)
    assert load_timings(tmp_path) == {"answer:answer": 4.0}
    assert load_timings(tmp_path / "missing") == {}


def test_saved_answer_speed_ends_at_its_last_call_not_at_save_time(tmp_path):
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 2)
    eta.add_stage("judge", "judge-x", 2)
    eta.start("answer", 2)
    clock.now += 10
    eta.finish_call("answer")
    clock.now += 10
    eta.finish_call("answer")
    eta.start("judge", 2)
    clock.now += 100  # a long judge stage must not count in the answer speed
    eta.finish_call("judge")
    eta.finish_call("judge")
    clock.now += 50  # nor the time until the timings are saved
    save_timings(tmp_path, eta)
    assert load_timings(tmp_path) == {"answer:under": 10.0, "judge:judge-x": 50.0}


def test_early_estimate_accounts_for_parallel_calls():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 16, concurrency=8)
    eta.start("answer", 16)
    clock.now += 20  # 8 calls of 20 s each run together: 2.5 s per call
    eta.finish_call("answer")
    assert eta.remaining_s() == (15 * 2.5, [])


def test_prior_is_kept_until_parallel_slots_fill():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 16, prior_s=3.0, concurrency=8)
    eta.start("answer", 16)
    clock.now += 20
    for _ in range(7):
        eta.finish_call("answer")
    assert eta.remaining_s() == (9 * 3.0, [])
    eta.finish_call("answer")  # 8 done: the measured speed takes over
    assert eta.remaining_s() == (8 * 2.5, [])


def test_speed_is_not_saved_from_a_run_smaller_than_concurrency(tmp_path):
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 2, concurrency=8)
    eta.start("answer", 2)
    clock.now += 10
    eta.finish_call("answer")
    eta.finish_call("answer")
    save_timings(tmp_path, eta)
    assert not (tmp_path / TIMINGS_FILE_NAME).exists()


def test_same_model_answering_and_judging_keeps_both_speeds(tmp_path):
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "same", 1)
    eta.add_stage("judge", "same", 1)
    eta.start("answer", 1)
    clock.now += 30
    eta.finish_call("answer")
    eta.start("judge", 1)
    clock.now += 3
    eta.finish_call("judge")
    save_timings(tmp_path, eta)
    assert load_timings(tmp_path) == {"answer:same": 30.0, "judge:same": 3.0}


def test_timings_file_that_is_not_an_object_is_replaced(tmp_path, caplog):
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 1)
    eta.start("answer", 1)
    clock.now += 4
    eta.finish_call("answer")
    for bad in ("[]", "1", "{not json"):
        (tmp_path / TIMINGS_FILE_NAME).write_text(bad, encoding="utf-8")
        assert load_timings(tmp_path) == {}
        save_timings(tmp_path, eta)  # must not raise
        assert json.loads((tmp_path / TIMINGS_FILE_NAME).read_text()) == {"answer:under": 4.0}


def test_save_timings_never_raises(tmp_path, monkeypatch, caplog):
    from personal_llm_benchmark import eta as eta_module

    def broken(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(eta_module, "update_json", broken)
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "under", 1)
    eta.start("answer", 1)
    clock.now += 4
    eta.finish_call("answer")
    save_timings(tmp_path, eta)
    assert "could not save timings" in caplog.text


def test_spanning_stage_keeps_one_plan_across_batches():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "m", 3, concurrency=1)
    eta.begin_run("answer")
    for _ in range(3):
        eta.start("answer", 1)  # a later batch does not restart the plan
        clock.now += 4
        eta.add_busy("answer", 4)
        eta.finish_call("answer")
    assert eta.remaining_s() == (0.0, [])
    assert eta.measured() == {"answer:m": 4.0}


def test_spanning_stage_speed_is_time_spent_calling_not_elapsed_time():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("judge", "j", 2, concurrency=1)
    eta.begin_run("judge")
    clock.now += 100  # time spent elsewhere, such as answering
    eta.start("judge", 1)
    eta.add_busy("judge", 6)
    eta.finish_call("judge")
    seconds, unknown = eta.remaining_s()
    assert unknown == [] and seconds == 6.0  # one call left at 6 s, not 100 s


def test_skip_takes_planned_calls_off_the_plan():
    clock = Clock()
    eta = Eta(clock)
    eta.add_stage("answer", "m", 2, concurrency=1)
    eta.begin_run("answer")
    eta.start("answer", 1)
    eta.add_busy("answer", 10)
    eta.finish_call("answer")
    assert eta.remaining_s()[0] == 10.0  # one call left at 10 s
    eta.skip("answer", 1)  # that one will not be made
    assert eta.remaining_s() == (0.0, [])
    eta.skip("answer", 5)  # never below zero
    assert eta.remaining_s() == (0.0, [])
