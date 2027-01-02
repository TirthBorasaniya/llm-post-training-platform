"""The clause extraction jobs pass the settings that the training and scoring code expects."""

import re
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.models import load_models
from llmplatform.train.config import load_train_config, resolve_stage_paths
from llmplatform.train.stages import build_stage_args, trainer_classes
from tests.launch.conftest import SHARED_WINDOWS, JobRun

pytestmark = pytest.mark.unit

DEMO = "scripts/contracts_demo.py"


def fits(run: JobRun) -> list[tuple[str, list[str]]]:
    """Return the environment and arguments of every training call."""
    return [
        (call["env"], call["argv"][call["argv"].index("fit") :])
        for call in run.calls
        if "fit" in call["argv"]
    ]


def config_of(root: Path, arguments: list[str]):
    overrides = [arguments[i + 1] for i, item in enumerate(arguments) if item == "--set"]
    return load_train_config(root / arguments[arguments.index("--config") + 1], overrides)


def test_check_job_runs_every_path_with_valid_settings(
    root: Path, job_runs: dict[str, JobRun]
) -> None:
    calls = fits(job_runs["contracts-check"])
    assert [env for env, _ in calls] == ["train", "train", "grpo"]
    configs = [config_of(root, arguments) for _, arguments in calls]
    assert [config.data.format for config in configs[:2]] == ["completion", "answers"]
    assert {config.optim.max_steps for config in configs} == {60}
    # GRPO starts from the SFT model of the same check, not from the base model
    paths = resolve_stage_paths(configs[2], load_models(), "/ckpt", "/data")
    assert paths.model_path == "/ckpt/check/contracts_sft/merged"
    # the steps of a speed measurement come from one process
    assert all("--no-resume" in arguments for _, arguments in calls)


def flat(settings: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return nested settings as one level with dotted names."""
    result: dict[str, Any] = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            result |= flat(value, f"{prefix}{name}.")
        else:
            result[f"{prefix}{name}"] = value
    return result


def test_check_job_differs_from_the_full_runs_only_where_it_must(
    root: Path, job_runs: dict[str, JobRun]
) -> None:
    """What the check leaves out fails first in a full run, after its wait in the queue."""
    checks = fits(job_runs["contracts-check"])
    full = [
        call
        for name in ("contracts-sft", "contracts-sft-shared", "contracts-grpo")
        for call in fits(job_runs[name])
    ]
    length = {"optim.max_steps", "checkpointing.save_steps"}
    # GRPO has only a short SFT model to start from, and a speed needs all of its steps
    start = {"model.init", "grpo.probe.enforce", "grpo.probe.compare_windows"}
    for (check_env, check), (full_env, run), allowed in zip(
        checks, full, (length, length, length | start), strict=True
    ):
        assert check_env == full_env
        ours, theirs = (flat(config_of(root, call).model_dump()) for call in (check, run))
        assert {name for name in ours if ours[name] != theirs[name]} <= allowed
        assert ours["tracking.enabled"] is True
    # and none of the jobs gives MLflow other variables than the rest
    used = [
        call["mlflow"] for run in job_runs.values() for call in run.calls if "fit" in call["argv"]
    ]
    assert used and all(variables == {} for variables in used)


def test_the_runbook_gives_the_command_of_the_shared_window_run(root: Path) -> None:
    text = (root / "docs/runbook.md").read_text(encoding="utf-8")
    assert f"scripts/run_job.sh contracts_train -- {' '.join(SHARED_WINDOWS)}" in text


@pytest.mark.parametrize("name", ["contracts-grpo", "contracts-grpo-no-trial"])
def test_grpo_tries_micro_batches_first_and_trains_in_any_case(
    job_runs: dict[str, JobRun], name: str
) -> None:
    commands = [argv[1:] for argv in job_runs[name].commands("python") if "--config" in argv]
    assert [argv[0] for argv in commands] == ["micro-batch", "fit", "merge"]
    # the choice belongs to these settings and this folder
    assert commands[0][1:] == commands[1][1:]
    # SFT has no engine to share the GPU with
    sft = job_runs["contracts-sft"].commands("python")
    assert not [argv for argv in sft if "micro-batch" in argv]


def outputs(run: JobRun) -> list[str]:
    """Return the output folder of every training call, below the checkpoints."""
    return [
        arguments[arguments.index("--output-dir") + 1].split("/checkpoints/")[1]
        for _, arguments in fits(run)
    ]


def test_check_job_continues_after_the_finished_parts(job_runs: dict[str, JobRun]) -> None:
    first, again = job_runs["contracts-check"], job_runs["contracts-check-again"]
    parts = ["check/contracts_sft", "check/contracts_sft_shared", "check/contracts_grpo"]
    assert outputs(first) == parts and outputs(again) == parts[2:]
    merges = [argv for argv in again.commands("python") if "merge" in argv]
    assert len(merges) == 1
    for run in (first, again):
        (server,) = run.commands("server")
        assert server[2].endswith("/check/contracts_sft/merged")
        (speed,) = (argv for argv in run.commands("python") if argv[1:2] == ["speed"])
        # both report all parts, wherever they were measured
        assert speed[speed.index("--runs") + 1 : speed.index("--answers")] == parts
        (predict,) = (argv for argv in run.commands("python") if argv[1:2] == ["predict"])
        name = predict[predict.index("--name") + 1]
        assert name == speed[-1] == server[server.index("--served-model-name") + 1]
        finish = [argv[-1] for argv in run.commands("python") if "--finish" in argv]
        assert finish == ["check/answers"]


def test_a_finished_part_without_its_merged_model_is_only_merged(
    job_runs: dict[str, JobRun],
) -> None:
    run = job_runs["contracts-check-merge"]
    commands = [
        (argv[1], argv[argv.index("--output-dir") + 1].rsplit("/", 1)[-1], "--no-resume" in argv)
        for argv in run.commands("python")
        if argv[0] == "scripts/train.py"
    ]
    # the training of a finished run ends at once, because it is marked as done
    assert commands == [
        ("fit", "contracts_sft", False),
        ("merge", "contracts_sft", False),
        ("fit", "contracts_sft_shared", False),
        ("merge", "contracts_sft_shared", False),
        ("micro-batch", "contracts_grpo", False),
        ("fit", "contracts_grpo", True),
        ("merge", "contracts_grpo", False),
    ]


@pytest.mark.parametrize("name", ["contracts-check-init", "contracts-check-init-node"])
def test_the_check_of_another_base_model_runs_its_sft_and_both_ways_to_answer(
    root: Path, job_runs: dict[str, JobRun], engine_source: Callable[[str], Path], name: str
) -> None:
    run = job_runs[name]
    ((_, arguments),) = fits(run)
    config = config_of(root, arguments)
    assert config.model.init == "minicpm5_2b" and config.optim.max_steps == 60
    # the time of a checkpoint is no training time, and a full run writes five times fewer
    assert config.checkpointing.save_steps == 60
    assert outputs(run) == ["check/contracts_sft-minicpm5_2b"]
    (server,) = run.commands("server")
    scripts = {argv[1]: argv for argv in run.commands("python") if argv[0].endswith("contracts.py")}
    predict, clock, speed = (scripts[name] for name in ("predict", "throughput", "speed"))
    assert clock[clock.index("--model") + 1] == server[2]
    assert server[2].endswith("/check/contracts_sft-minicpm5_2b/merged")
    for option in ("--name", "--tokenizer", "--limit"):
        assert clock[clock.index(option) + 1] == predict[predict.index(option) + 1]
    assert speed[speed.index("--runs") + 1 : speed.index("--answers")] == outputs(run)
    assert speed[-2:] == ["--init", "minicpm5_2b"]
    # checks of two models can run at the same time, and a server is judged by its own log
    logs = {
        launch[launch.index("--log") + 1]
        for check in ("contracts-check", name)
        for launch in job_runs[check].commands("python")
        if "llmplatform.serve.launch" in launch
    }
    assert logs == {"logs/contracts_check.log", "logs/contracts_check_minicpm5_2b.log"}
    # what the way without a server uses of the pinned engine
    source = engine_source("vllm")
    engine = (source / "entrypoints/llm.py").read_text()
    assert "def reset_prefix_cache(" in engine and "use_tqdm: bool" in engine
    assert "self.num_cached_tokens = num_cached_tokens" in (source / "outputs.py").read_text()
    settings = (source / "engine/arg_utils.py").read_text()
    for name in ("max_model_len", "gpu_memory_utilization", "enable_prefix_caching"):
        assert f"    {name}: " in settings


def places(run: JobRun) -> dict[str, str]:
    """Return where a job had the base model, the merged one, and the tokenizer of the windows."""
    found = {}
    for call in run.calls:
        argv = call["argv"]
        if argv[-2:-1] == ["fetch"]:
            found[argv[-1]] = call["hf_home"]
        elif argv[:1] == ["scripts/train.py"]:
            found[argv[1]] = call["hf_home"]
        if "--merged-dir" in argv:
            found["merged"] = argv[argv.index("--merged-dir") + 1]
        if call["kind"] == "server":
            found["served"] = argv[2]
        if argv[1:2] == ["throughput"]:
            found["timed"] = argv[argv.index("--model") + 1]
    return found


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("contracts-check-init-node", "minicpm5_2b"),
        ("contracts-size", "minicpm5_2b"),
        ("contracts-size-seed", "granite_4_2_8b"),
    ],
)
def test_models_stay_on_the_node_and_go_with_the_job(
    job_runs: dict[str, JobRun], name: str, model: str
) -> None:
    """The shared disk of a cluster can take most of an hour to read a model of this size."""
    run = job_runs[name]
    found = places(run)
    for step in (model, "fit", "merge", "merged", "served"):
        assert found[step].startswith(f"{run.node}/llmplatform-"), step
    assert found["served"] == found["merged"] == found.get("timed", found["merged"])
    assert run.left == []
    # only a few small files of the model that cuts the windows are read
    assert found["student_base"].endswith(f"/roots/{name}/hf")
    # what has to outlive the job is on the shared disk
    assert all("/checkpoints/" in argv[argv.index("--output-dir") + 1] for _, argv in fits(run))
    (submitted,) = run.commands("sbatch")
    assert "--mem=96G" in submitted


@pytest.mark.parametrize("name", ["contracts-check-init", "contracts-size-local"])
def test_a_single_machine_keeps_its_models_in_the_storage_root(
    job_runs: dict[str, JobRun], name: str
) -> None:
    run = job_runs[name]
    found = places(run)
    assert found["fit"] == found["student_base"] and found["fit"].endswith(f"/roots/{name}/hf")
    assert "/checkpoints/" in found["merged"] and found["served"] == found["merged"]
    assert run.left == []


def test_one_job_trains_answers_and_times_a_candidate(
    root: Path, job_runs: dict[str, JobRun]
) -> None:
    def steps(name: str) -> list[str]:
        scripts = ("scripts/train.py", "scripts/contracts.py")
        return [argv[1] for argv in job_runs[name].commands("python") if argv[0] in scripts]

    # the check of every candidate is read first, and speed is a property of the model
    assert steps("contracts-size") == ["plan", "fit", "merge", "predict", "score", "throughput"]
    assert steps("contracts-size-seed") == ["fit", "merge", "predict", "score"]
    for name, run, model, seed in (
        ("contracts-size", "contracts_sft_minicpm5_2b", "minicpm5_2b", 42),
        ("contracts-size-seed", "contracts_sft_granite_4_2_8b_s43", "granite_4_2_8b", 43),
    ):
        ((_, arguments),) = fits(job_runs[name])
        config = config_of(root, arguments)
        assert (config.model.init, config.seed) == (model, seed)
        assert outputs(job_runs[name]) == [run]
        # nothing but the model, the seed, and the kept checkpoints differs from the 1.5B model
        ((_, reference),) = fits(job_runs["contracts-sft"])
        ours, theirs = (flat(config_of(root, call).model_dump()) for call in (arguments, reference))
        changed = {key for key in ours if ours[key] != theirs[key]}
        assert changed <= {"model.init", "seed", "checkpointing.save_total_limit"}
        named = [
            argv[argv.index("--name") + 1]
            for argv in job_runs[name].commands("python")
            if "--name" in argv
        ]
        assert set(named) == {run}


def steps_of(run: JobRun) -> list[str]:
    """Return the commands of the training, answering, and report scripts in order."""
    scripts = ("scripts/train.py", "scripts/contracts_release.py", "scripts/contracts_rewards.py")
    return [argv[1] for argv in run.commands("python") if argv[0] in scripts]


@pytest.mark.parametrize("name", ["contracts-reward", "contracts-reward-local"])
def test_one_job_trains_answers_and_reports_a_run_of_the_rewards(
    root: Path, job_runs: dict[str, JobRun], name: str
) -> None:
    run = job_runs[name]
    assert run.status == 0, run.output[-2000:]
    # the weights and prompts are compared with the other runs before the training, and there is no
    # merged model whose answers could be mixed with those of the checkpoints
    assert steps_of(run) == [
        *("run-args", "inputs", "micro-batch", "fit"),
        *("server-args", "checkpoints", "report"),
    ]
    ((environment, arguments),) = fits(run)
    config = config_of(root, arguments)
    assert environment == "grpo" and config.grpo is not None
    assert (config.grpo.reward, config.seed, config.optim.max_steps) == ("containment", 42, 496)
    assert config.grpo.probe.enforce is False and config.checkpointing.save_total_limit == 20
    assert outputs(run) == ["contracts_grpo_leaky"]
    trial = next(argv for argv in run.commands("python") if argv[1:2] == ["micro-batch"])
    assert trial[2:] == arguments[1:]
    (client,) = (argv for argv in run.commands("python") if argv[1:2] == ["checkpoints"])
    assert "--answers-only" in client and "contracts_grpo_leaky" in client
    (server,) = run.commands("server")
    modules = server[server.index("--lora-modules") + 1 :]
    assert [item.split("=")[0] for item in modules] == ["checkpoint-50"]


def test_a_run_of_the_rewards_reads_its_models_from_the_node(job_runs: dict[str, JobRun]) -> None:
    run = job_runs["contracts-reward"]
    ((_, arguments),) = fits(run)
    copy = arguments[arguments.index("--model-copy") + 1]
    assert copy.startswith(f"{run.node}/llmplatform-") and copy.endswith("/contracts_sft/merged")
    # this command runs for real and reads the copy
    (inputs,) = (argv for argv in run.commands("python") if argv[1:2] == ["inputs"])
    assert inputs[inputs.index("--model") + 1] == copy and run.left == []
    homes = [
        call["hf_home"] for call in run.calls if call["argv"][-2:] == ["fetch", "student_base"]
    ]
    # the whole base model on the node for the server, and small files of the shared one for windows
    assert homes[0].startswith(f"{run.node}/llmplatform-")
    assert homes[1].endswith("/roots/contracts-reward/hf")
    (submitted,) = run.commands("sbatch")
    assert "--mem=96G" in submitted
    # a single machine has no node to copy to
    ((_, arguments),) = fits(job_runs["contracts-reward-local"])
    copy = arguments[arguments.index("--model-copy") + 1]
    assert copy.endswith("/roots/contracts-reward-local/checkpoints/contracts_sft/merged")


@pytest.mark.parametrize("name", ["contracts-reward-penalized", "contracts-reward-no-result"])
def test_the_run_against_the_check_ends_with_its_result(
    root: Path, job_runs: dict[str, JobRun], name: str
) -> None:
    run, leaky = job_runs[name], job_runs["contracts-reward"]
    # the answers of the leaky run can be gone, and the run is finished without this last command
    assert run.status == 0, run.output[-2000:]
    ((_, ours),), ((_, theirs),) = fits(run), fits(leaky)
    config, other = config_of(root, ours), config_of(root, theirs)
    assert config.grpo is not None and other.grpo is not None
    assert config.grpo.penalty > 0.0 == other.grpo.penalty
    assert (config.seed, config.optim.max_steps) == (other.seed, other.optim.max_steps)
    assert outputs(run) == ["contracts_grpo_penalized"] and steps_of(run) == steps_of(leaky)
    result = ["scripts/contracts_penalty.py", "report", "--runs", "contracts_grpo_penalized"]
    assert run.commands("python")[-1] == [*result, "--dry-run"]
    assert ("no result for D-066" in run.output) is (name == "contracts-reward-no-result")
    assert all(argv[0] != result[0] for argv in leaky.commands("python"))


@pytest.mark.parametrize(
    ("name", "message", "last"),
    [
        ("reward-no-answers", "answer with the checkpoints of contracts_sft first", "run-args"),
        ("reward-no-contracts", "data.zip does not exist; run the contracts_data job", "run-args"),
        ("reward-training-fails", "", "fit"),
    ],
)
def test_a_run_of_the_rewards_that_cannot_go_on_reports_nothing(
    job_runs: dict[str, JobRun], name: str, message: str, last: str
) -> None:
    run = job_runs[name]
    assert run.status != 0 and message in run.output and run.left == []
    assert steps_of(run)[-1] == last


def test_the_monitors_read_text_and_activations_on_the_node(job_runs: dict[str, JobRun]) -> None:
    run = job_runs["contracts-monitors"]
    assert run.status == 0, run.output[-2000:]
    calls = [
        (call["argv"][1], call["env"])
        for call in run.calls
        if call["argv"][:1] == ["scripts/contracts_monitors.py"]
    ]
    assert calls == [
        ("select", "core"),
        ("text-model", "core"),
        ("text", "serve-vllm"),
        ("read", "monitor"),
        ("report", "core"),
    ]
    # the model that checks the quotes is not one of those that are watched
    (server,) = run.commands("server")
    assert server[2].endswith("/hub/granite_4_2_8b")
    assert server[server.index("--served-model-name") + 1] == "text-monitor"
    (client,) = (argv for argv in run.commands("python") if argv[1:2] == ["text"])
    assert client[client.index("--base-url") + 1] == "http://127.0.0.1:8000/v1"
    # both models are on the node, also when the activations are read, and go with the job
    homes = {
        call["hf_home"]
        for call in run.calls
        if call["argv"][-2:-1] == ["fetch"] or call["argv"][1:2] == ["read"]
    }
    assert len(homes) == 1 and homes.pop().startswith(f"{run.node}/llmplatform-")
    assert run.left == []
    # and so are the activations, from which the report is made, and the cache of the server
    folders = {
        call["node_dir"] for call in run.calls if call["argv"][1:2] in (["read"], ["report"])
    }
    (folder,) = folders
    assert folder.startswith(f"{run.node}/llmplatform-")
    (cache,) = {call["vllm_cache"] for call in run.calls if call["kind"] == "server"}
    assert cache == f"{folder}/vllm"
    # without the finished runs the job ends before it needs a GPU
    failed = job_runs["monitors-no-runs"]
    assert failed.status != 0 and not failed.commands("server") and failed.left == []


def test_the_merge_is_measured_without_a_gpu(job_runs: dict[str, JobRun]) -> None:
    run = job_runs["contracts-rounding"]
    asked = [argv[1:] for argv in run.commands("python") if argv[1:2] == ["rounding"]]
    assert asked == [["rounding", "--run", name] for name in ("contracts_sft", "contracts_grpo")]
    (submitted,) = run.commands("sbatch")
    assert not [option for option in submitted if option.startswith("--gres")]


def test_a_seed_that_nobody_asked_for_ends_at_once(job_runs: dict[str, JobRun]) -> None:
    run = job_runs["contracts-size-no-seed"]
    assert "asks for no run with seed 44" in run.output and not fits(run)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("size-check-says-stop", "nothing is trained"),
        ("size-no-download", "cannot download minicpm5_2b"),
        ("size-full-disk", "need 50 GB on a disk of the node"),
        ("size-training-fails", ""),
    ],
)
def test_a_size_job_that_cannot_go_on_fails_and_leaves_no_model(
    job_runs: dict[str, JobRun], name: str, message: str
) -> None:
    run = job_runs[name]
    assert run.status != 0 and message in run.output and run.left == []
    assert not run.commands("server")
    assert bool(fits(run)) == (name == "size-training-fails")


def test_a_download_is_tried_again_and_at_last_another_way(job_runs: dict[str, JobRun]) -> None:
    calls = job_runs["size-no-download"].calls
    assert [call["xet"] for call in calls if call["argv"][-2:-1] == ["fetch"]] == [
        True,
        True,
        False,
    ]


def test_models_are_downloaded_and_compared_without_a_gpu(job_runs: dict[str, JobRun]) -> None:
    fetch = job_runs["fetch-models"]
    asked = [argv[-1] for argv in fetch.commands("python") if argv[-2:-1] == ["fetch"]]
    assert asked == ["minicpm5_2b", "granite_4_2_8b"]
    (submitted,) = fetch.commands("sbatch")
    assert not [option for option in submitted if option.startswith("--gres")]
    comparison = job_runs["contracts-sizes"].commands("python")
    assert ["scripts/contracts_release.py", "sizes"] in comparison
    clock = job_runs["contracts-throughput"].commands("python")
    (measure,) = (argv for argv in clock if argv[1:2] == ["throughput"])
    # this run has no merged model, so the registry is asked for one
    assert measure[measure.index("--model") + 1].endswith("/hub/contracts_sft")
    assert measure[measure.index("--name") + 1] == "contracts_sft" and "--limit" not in measure


def test_seed_runs_get_their_own_directory(root: Path, job_runs: dict[str, JobRun]) -> None:
    run = job_runs["contracts-sft-seed"]
    ((_, arguments),) = fits(run)
    assert config_of(root, arguments).seed == 43
    outputs = [
        call["argv"][call["argv"].index("--output-dir") + 1]
        for call in run.calls
        if "--output-dir" in call["argv"]
    ]
    assert len(outputs) == 2 and all(path.endswith("/contracts_sft_s43") for path in outputs)


def test_answers_come_from_the_served_model(job_runs: dict[str, JobRun]) -> None:
    for name, model in (
        ("contracts-predict", "contracts_sft"),
        ("contracts-predict-test", "base_1_5b"),
    ):
        run = job_runs[name]
        (server,) = run.commands("server")
        assert server[server.index("--served-model-name") + 1] == model
        predict, score = (
            argv for argv in run.commands("python") if argv[0] == "scripts/contracts.py"
        )
        assert predict[predict.index("--name") + 1] == score[score.index("--name") + 1] == model
        assert predict[predict.index("--base-url") + 1] == "http://127.0.0.1:8000/v1"
        assert ("--release" in predict) == ("--release" in score) == (name.endswith("test"))


def test_one_server_offers_every_checkpoint_of_a_run(job_runs: dict[str, JobRun]) -> None:
    run = job_runs["contracts-checkpoints"]
    (server,) = run.commands("server")
    assert server[2].endswith("/hub/base")
    modules = server[server.index("--lora-modules") + 1 :]
    assert [item.split("=")[0] for item in modules] == ["checkpoint-250", "checkpoint-500"]
    assert server[server.index("--max-lora-rank") + 1] == "32"
    (client,) = (argv for argv in run.commands("python") if argv[1:2] == ["checkpoints"])
    assert client[client.index("--run") + 1] == "contracts_sft"
    assert client[client.index("--base-url") + 1] == "http://127.0.0.1:8000/v1"
    assert "--tokenizer" in client


def test_every_model_answers_the_windows_of_the_small_model(job_runs: dict[str, JobRun]) -> None:
    """Another tokenizer would cut other windows, and the scores could not be compared."""
    seen = {}
    for name, command in (
        ("contracts-predict", "predict"),
        ("contracts-predict-test", "predict"),
        ("contracts-check", "predict"),
        ("contracts-checkpoints", "checkpoints"),
        ("contracts-reward", "checkpoints"),
        ("contracts-load", "load-test"),
        ("contracts-test", "test-answers"),
    ):
        run = job_runs[name]
        asked = [argv for argv in run.commands("python") if argv[-2:] == ["fetch", "student_base"]]
        assert asked, name
        (client,) = (argv for argv in run.commands("python") if argv[1:2] == [command])
        seen[name] = client[client.index("--tokenizer") + 1]
    assert len({Path(path).name for path in seen.values()}) == 1, seen
    (server,) = job_runs["contracts-predict"].commands("server")
    assert not seen["contracts-predict"].startswith(server[2])


def test_load_test_serves_both_releases_with_adapters_loaded_at_run_time(
    job_runs: dict[str, JobRun], engine_source: Callable[[str], Path]
) -> None:
    run = job_runs["contracts-load"]
    (server,) = run.commands("server")
    assert "--enable-lora" in server and "--lora-modules" not in server
    # the largest of the two ranks, and room for both releases in one batch
    assert server[server.index("--max-lora-rank") + 1] == "64"
    assert server[server.index("--max-loras") + 1] == "2"
    launch = next(argv for argv in run.commands("python") if "llmplatform.serve.launch" in argv)
    variables = [launch[i + 1] for i, item in enumerate(launch) if item == "--env"]
    # the server has the routes for loading adapters and for emptying its cache only with these
    assert variables == ["VLLM_ALLOW_RUNTIME_LORA_UPDATING=True", "VLLM_SERVER_DEV_MODE=1"]
    source = engine_source("vllm")
    for variable in variables:
        assert variable.split("=")[0] in (source / "envs.py").read_text()
    routes = (source / "entrypoints/serve/lora/api_router.py").read_text()
    assert '"/v1/load_lora_adapter"' in routes and '"/v1/unload_lora_adapter"' in routes
    fields = (source / "entrypoints/serve/lora/protocol.py").read_text()
    assert "lora_name: str" in fields and "lora_path: str" in fields
    (client,) = (argv for argv in run.commands("python") if argv[1:2] == ["load-test"])
    assert (
        client[client.index("--release") + 1] == "v1" and client[client.index("--next") + 1] == "v2"
    )


def test_sealed_test_is_answered_by_the_adapter_of_the_release(
    job_runs: dict[str, JobRun],
) -> None:
    run = job_runs["contracts-test"]
    (server,) = run.commands("server")
    assert server[2].endswith("/hub/base")  # the base model, not a merged one
    ((name, path),) = (item.split("=") for item in server[server.index("--lora-modules") + 1 :])
    assert name == "v2" and path.endswith("/releases/v2/adapter")
    assert server[server.index("--max-lora-rank") + 1] == "64"
    (client,) = (argv for argv in run.commands("python") if argv[1:2] == ["test-answers"])
    assert client[client.index("--release") + 1] == "v2"
    # scoring opens the split and stays a separate command
    assert not [argv for argv in run.commands("python") if argv[1:2] in (["test"], ["score"])]


@pytest.mark.parametrize("use_vllm", [True, False])
def test_grpo_arguments_exist_in_the_pinned_trainer(root: Path, use_vllm: bool) -> None:
    config = load_train_config(
        root / "configs/train/contracts_grpo.yaml", [f"grpo.use_vllm={str(use_vllm).lower()}"]
    )
    args = build_stage_args(config, Path("/out"), o_report=False)
    names = {field.name for field in fields(trainer_classes("grpo")[0])}
    assert set(args) <= names
    assert args["scale_rewards"] == "none" and args["repetition_penalty"] == 1.0
    assert ("vllm_mode" in args) is use_vllm
    batch = config.optim.per_device_train_batch_size * config.optim.gradient_accumulation_steps
    assert config.grpo is not None and batch % config.grpo.num_generations == 0


def test_grpo_environment_has_a_vllm_that_the_pinned_trainer_supports(root: Path) -> None:
    import trl
    from packaging.version import Version

    source = (Path(trl.__file__).parent / "import_utils.py").read_text()
    limits = re.search(
        r'Version\("([\d.]+)"\) <= _vllm_base_version < Version\("([\d.]+)"\)', source
    )
    pinned = re.search(r"^vllm==(\S+)$", (root / "envs/grpo.txt").read_text(), flags=re.MULTILINE)
    assert limits is not None and pinned is not None
    assert Version(limits.group(1)) <= Version(pinned.group(1)) < Version(limits.group(2))


def test_the_demo_job_scores_the_files_it_built(job_runs: dict[str, JobRun]) -> None:
    def scripts(name: str) -> list[list[str]]:
        run = job_runs[name]
        assert {call["env"] for call in run.calls if call["argv"][:1] == [DEMO]} == {"demo"}
        return [argv[1:] for argv in run.commands("python") if argv[0] == DEMO]

    build, score, threshold, update, compare = scripts("contracts-demo")
    names = [argv[0] for argv in (build, score, threshold, update, compare)]
    assert names == ["build", "score", "threshold", "build", "compare"]
    folder = build[build.index("--output") + 1]
    assert compare == ["compare", "--bundle", folder]
    assert (
        folder == score[score.index("--bundle") + 1] == threshold[threshold.index("--bundle") + 1]
    )
    assert int(score[score.index("--cpus") + 1]) >= 1
    # the page gets the threshold, and the model file is not built a second time
    assert update == [*build, "--keep"]
    (submitted,) = job_runs["contracts-demo"].commands("sbatch")
    assert "--cpus-per-task=32" in submitted
    assert not [option for option in submitted if option.startswith("--gres")]
    assert "--keep" not in build
    # the model file of an earlier job is not built a second time
    again = scripts("contracts-demo-again")
    assert [argv[0] for argv in again] == names and "--keep" in again[0]
    # the time is measured on the cores and in the memory of a small host, with the same files
    update, clock = scripts("contracts-demo-time")
    assert (update[0], clock[0]) == ("build", "time") and "--keep" in update
    assert update[update.index("--output") + 1] == clock[clock.index("--bundle") + 1]
    (submitted,) = job_runs["contracts-demo-time"].commands("sbatch")
    assert {"--cpus-per-task=2", "--mem=8G"} <= set(submitted)
