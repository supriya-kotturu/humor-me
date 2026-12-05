"""The training-run record: numbers from trainer_state.json, the curves smoothed, nothing else."""
import json

import pytest

from sim import train_runs as trn


def state(losses, epochs=2, evals=(), dpo=False):
    n = len(losses)
    h = []
    for i, l in enumerate(losses, 1):
        r = {"step": i, "epoch": epochs * i / n, "loss": l, "mean_token_accuracy": 0.8, "num_tokens": 100.0 * i}
        if dpo:
            r.update({"rewards/accuracies": 1.0, "rewards/margins": 2.0})
        h.append(r)
    for e, v in evals:
        h.append({"step": int(n * e / epochs), "epoch": float(e), "eval_loss": v})
    return {"global_step": n, "num_train_epochs": epochs, "log_history": h}


def test_rolling_mean_starts_at_step_one_and_averages_the_last_k():
    assert trn.rolling([1, 2, 3, 4], k=2) == [1.0, 1.5, 2.5, 3.5]
    assert trn.rolling([5.0], k=10) == [5.0]


def test_summary_counts_epochs_final_and_eval_loss():
    s = trn.summarize(state([1.0] * 10 + [0.5] * 10, evals=[(1, 0.6), (2, 0.7)]), "sft")
    assert s["steps"] == 20 and s["steps_per_epoch"] == 10 and s["first_loss"] == 1.0
    assert s["final_loss"] == pytest.approx(0.5) and s["mean_loss"] == pytest.approx(0.75)
    assert s["train_loss_by_epoch"] == {"1": pytest.approx(1.0), "2": pytest.approx(0.5)}
    assert s["eval_loss_by_epoch"] == {"1": 0.6, "2": 0.7}
    assert len(s["curve"]) == 20 and "final_reward_accuracy" not in s


def test_dpo_runs_report_reward_accuracy_and_margin():
    s = trn.summarize(state([0.693, 0.5, 0.3], epochs=1, dpo=True), "dpo")
    assert s["final_reward_accuracy"] == 1.0 and s["final_reward_margin"] == 2.0


def test_record_holds_only_known_runs_and_no_text(tmp_path, monkeypatch):
    monkeypatch.setattr(trn, "RUNS_DIR", tmp_path)
    (tmp_path / "trainer_state_S2.json").write_text(json.dumps(state([0.9, 0.8])), encoding="utf-8")
    p = trn.params()
    assert list(p["files"]) == ["S2"]
    res = trn.run(**p)
    assert set(res["runs"]) == {"S2"} and res["runs"]["S2"]["checkpoint"] == "sft_S2/checkpoint-218"
    text = json.dumps(res["runs"])
    assert "completion" not in text and "prompt" not in text


def dpo_state(val, steps=6, epochs=3):
    """Six logged steps over three epochs; `val` is one dict of eval_ metrics per epoch."""
    h = [{"step": i, "epoch": epochs * i / steps, "loss": 0.7 - 0.05 * i, "rewards/accuracies": 0.5, "rewards/margins": 0.1 * i,
          "rewards/chosen": 0.05 * i, "rewards/rejected": -0.05 * i, "logps/chosen": -100.0, "logps/rejected": -110.0} for i in range(1, steps + 1)]
    h += [{"step": 2 * e, "epoch": float(e), **{f"eval_{k}": v for k, v in m.items()}} for e, m in enumerate(val, 1)]
    return {"global_step": steps, "num_train_epochs": epochs, "log_history": h}


def v(loss, margin=0.5, chosen=0.1):
    return {"loss": loss, "rewards/margins": margin, "rewards/chosen": chosen, "rewards/rejected": chosen - margin, "rewards/accuracies": 0.6,
            "logps/chosen": -100.0, "logps/rejected": -110.0}


def test_dpo_run_with_validation_lands_per_epoch_train_and_val_numbers():
    s = trn.summarize(dpo_state([v(0.65), v(0.60), v(0.61)]), "dpo")
    assert set(s["dpo_by_epoch"]) == {"1", "2", "3"} and s["dpo_by_epoch"]["2"]["val"]["loss"] == 0.60
    assert s["dpo_by_epoch"]["1"]["train"]["logps/chosen"] == -100.0 and "rewards/chosen" in s["dpo_by_epoch"]["3"]["val"]
    assert s["pick"]["picked"] == 2 and s["eval_loss_by_epoch"] == {"1": 0.65, "2": 0.60, "3": 0.61}
    assert "dpo_by_epoch" not in trn.summarize(state([0.6, 0.5], epochs=1, dpo=True), "dpo")  # runs without validation are unchanged


def test_pick_rule_lowest_loss_then_earlier_on_a_tie_then_flag_a_falling_chosen():
    by = lambda *vals: {str(e): {"train": {}, "val": x} for e, x in enumerate(vals, 1)}  # noqa: E731
    assert trn.pick_epoch(by(v(0.65), v(0.60), v(0.58)))["picked"] == 3
    assert trn.pick_epoch(by(v(0.60), v(0.595), v(0.592)))["picked"] == 1  # all within 0.01 of the lowest
    assert trn.pick_epoch(by(v(0.62), v(0.60), v(0.5905)))["picked"] == 2  # epoch 3 is tied with the lowest; 2 is within 0.01 of it too
    bad = v(0.55, margin=0.4, chosen=-0.5)  # chosen reward fell by more than the margin gained
    r = trn.pick_epoch(by(v(0.65), v(0.60), bad))
    assert r["picked"] == 2 and r["moved_for_logps_chosen"] and r["flagged"] == {1: False, 2: False, 3: True}
    assert trn.pick_epoch(by(v(0.6, margin=0.9, chosen=-0.5), v(0.7)))["picked"] == 1 and trn.pick_epoch({})["picked"] is None
