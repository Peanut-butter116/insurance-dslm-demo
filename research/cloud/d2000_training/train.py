"""Run the archived trainer with private session handoffs and no benchmark generation."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

from cloud.d2000_training.prepare import INPUT, ROOT, RUN_ID, WORK, require, sha

RECEIPT = WORK / "d2000_train_receipt.json"
WORKER = Path(__file__).resolve().parents[1] / "d1000" / "train_worker.py"
WORKER_PIN = "153654444ed5189bd7f0dfba8bb7d003c1770b855286cd2241ba4557b2ee03ab"
TEMPLATE_PIN = "a81fa42ad89f88c79d32f8f52c1cc7b1abfce90774437022e1cb22ce741ae86b"
CHECKPOINT_FILES = ("COMPLETE.json", "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                    "adapter_model.safetensors", "adapter_config.json")


def checkpoint_files(path, uses_scaler):
    files = CHECKPOINT_FILES + (("scaler.pt",) if uses_scaler else ())
    require(all((path / name).is_file() for name in files), "complete optimizer checkpoint")
    return files


def verify_checkpoint(path, uses_scaler, expected=None):
    files = checkpoint_files(path, uses_scaler)
    state = json.loads((path / "trainer_state.json").read_text())
    require(state["global_step"] == int(path.name.removeprefix("checkpoint-")), "checkpoint step")
    marker = json.loads((path / "COMPLETE.json").read_text())
    require(marker["complete"] is True and marker["step"] == state["global_step"], "checkpoint marker")
    if expected is not None:
        require({name: sha(path / name) for name in files} == expected, "checkpoint file hashes")
    return state


def derive_worker(settings, historical):
    require(sha(WORKER) == WORKER_PIN, "historical trainer source hash")
    source = WORKER.read_text()
    # Remove only benchmark generation. Preserve the entire historical smoke,
    # fitting, save and reload path. A session can stop only after a durable save.
    boundary = "    # Independent base/SFT,"
    require(source.count(boundary) == 1, "historical worker end")
    source = source[:source.index(boundary)]

    def patch(old, new):
        nonlocal source
        require(source.count(old) == 1, "exact historical worker patch site")
        source = source.replace(old, new)

    patch("        trainer=Trainer(", """                if mode == 'full':
                    after_save(state, control)
            def on_train_begin(self,args,state,control,**kw):
                if mode == 'full':
                    check_schedule(state)
            def on_epoch_end(self,args,state,control,**kw):
                if (mode == 'full' and control.should_training_stop
                    and state.global_step < state.max_steps and abs(state.epoch - round(state.epoch)) > 1e-8):
                    control.should_evaluate = False
        check_arguments(args)
        trainer=Trainer(""")
    patch("        if mode=='full':assert trainer.state.epoch>=tc['epochs']-.001,'Partial epochs cannot pass'",
          """        if mode == 'full' and trainer.state.global_step < trainer.state.max_steps:
            return
        if mode=='full':assert trainer.state.epoch>=tc['epochs']-.001,'Partial epochs cannot pass'""")
    completed_checkpoint = None
    current_state = None
    started = time.monotonic()

    def after_save(state, control):
        nonlocal completed_checkpoint, current_state
        completed_checkpoint = state.global_step
        current_state = state
        print(json.dumps({"event": "optimizer_checkpoint_saved", "step": state.global_step,
                          "planned_steps": state.max_steps, "epoch": state.epoch}), flush=True)
        # Leave ample time to close Kaggle output even when an individual step
        # takes several minutes. Never stop at the start of the final epoch.
        if state.global_step < state.max_steps and (
            time.monotonic() - started >= 6 * 3600
            or state.global_step >= settings["start_step"] + 125
        ):
            control.should_training_stop = True

    def check_arguments(args):
        import torch

        bf16 = torch.cuda.is_bf16_supported()
        expected = {"optim": "adamw_torch_fused", "lr_scheduler_type": "linear", "warmup_steps": 0,
                    "weight_decay": 0.0, "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
                    "max_grad_norm": 1.0, "fp16": not bf16, "bf16": bf16, "per_device_train_batch_size": 1,
                    "per_device_eval_batch_size": 1, "gradient_accumulation_steps": 8,
                    "gradient_checkpointing": True, "save_steps": 25, "num_train_epochs": 2,
                    "seed": 0, "data_seed": 0}
        require(all(getattr(args, key) == value for key, value in expected.items()), "historical Trainer arguments")
        expected.update(learning_rate=args.learning_rate, load_best_model_at_end=args.load_best_model_at_end)
        (ROOT / "resolved_trainer_arguments.json").write_text(json.dumps(expected, indent=2) + "\n")
        (ROOT / "exact_trainer_arguments.json").write_text(json.dumps(args.to_dict(), indent=2, default=str) + "\n")

    def check_schedule(state):
        require(state.global_step == settings["start_step"], "trainer resume step")
        if historical:
            require(state.max_steps == historical["planned_steps"], "scheduler step budget across sessions")
        print(json.dumps({"event": "training_session", "start_step": state.global_step,
                          "planned_steps": state.max_steps}), flush=True)

    namespace = dict(after_save=after_save, check_arguments=check_arguments, check_schedule=check_schedule)
    exec(compile(source, str(WORKER), "exec"), namespace)
    namespace["run"](ROOT, "ministral3b")
    return completed_checkpoint, current_state


def prepare_inputs(settings):
    [export] = list(INPUT.rglob("d2000_export_receipt.json"))
    exported = json.loads(export.read_text())
    manifest_pin = exported["bundle_manifest_sha256"]
    source = export.parent / RUN_ID
    require(exported["status"] == "export_ready" and exported["run_id"] == RUN_ID
            and manifest_pin == settings["export_manifest"], "approved private export binding")
    require(sha(source / "bundle" / "manifest.json") == manifest_pin, "mounted training export manifest hash")
    require(sha(source / "bundle" / "ministral3b-train.jsonl") == exported["training_jsonl_sha256"],
            "training export hash")
    hashes = json.loads((source / "bundle" / "bundle_hashes.json").read_text())
    require(sha(source / "bundle" / "ministral3b-validation.jsonl") == hashes["ministral3b-validation.jsonl"],
            "validation export hash")
    shutil.copytree(source, ROOT)
    runtime = exported["d1000_replay"]
    stage_versions = {name: importlib.metadata.version(name) for name in runtime["versions"]}
    require(stage_versions == runtime["versions"], "D1000 training dependency versions")
    import torch
    from experiments import core
    device_count = torch.cuda.device_count()
    devices = [torch.cuda.get_device_name(index) for index in range(device_count)]
    print(json.dumps(dict(event="cuda_runtime", available=torch.cuda.is_available(), devices=devices,
                          torch_cuda=torch.version.cuda,
                          bf16_supported=torch.cuda.is_bf16_supported() if devices else None)), flush=True)
    require(torch.cuda.is_available() and device_count == 1
            and devices == [runtime["gpu"]] == ["Tesla T4"], "exact D1000 Tesla T4 runtime")
    config = json.loads((ROOT / "config.json").read_text())
    core.config = lambda: config
    tokenizer = core.load_tokenizer("ministral3b")
    require(hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest() == TEMPLATE_PIN, "chat template pin")
    previous = None
    settings["start_step"] = 0
    if settings["previous"]:
        [previous_path] = list(INPUT.rglob("d2000_train_receipt.json"))
        previous = json.loads(previous_path.read_text())
        require(previous["status"] == "checkpoint_ready" and previous["run_id"] == RUN_ID
                and previous["manifest_sha256"] == manifest_pin
                and previous["segment"] == settings["segment"] - 1
                and previous["completed_steps"] == settings["previous_step"], "previous part receipt")
        prior_run = previous_path.parent / RUN_ID / "runs" / "ministral3b"
        run = ROOT / "runs" / "ministral3b"
        run.mkdir(parents=True)
        shutil.copytree(prior_run / "smoke", run / "smoke")
        name = f"checkpoint-{previous['completed_steps']}"
        checkpoint = prior_run / "full" / "checkpoints" / name
        expect_scaler = previous["training_arguments"]["fp16"]
        require(expect_scaler == (not torch.cuda.is_bf16_supported()), "resume precision")
        verify_checkpoint(checkpoint, expect_scaler, previous["checkpoint_files"])
        shutil.copytree(checkpoint, run / "full" / "checkpoints" / name)
        settings["start_step"] = previous["completed_steps"]
    return exported, previous, stage_versions


def run(settings):
    from experiments import core

    exported, previous, versions = prepare_inputs(settings)
    step, state = derive_worker(settings, previous)
    out = ROOT / "runs" / "ministral3b"
    smoke = json.loads((out / "smoke" / "receipt.json").read_text())
    require(smoke["passed"] and smoke["dataset_manifest_sha256"] == exported["bundle_manifest_sha256"],
            "historical smoke binding")
    paths = list((out / "full" / "checkpoints").glob("checkpoint-*"))
    require(paths, "saved optimizer checkpoint")
    checkpoint = max(paths, key=lambda path: int(path.name.removeprefix("checkpoint-")))
    arguments = json.loads((ROOT / "resolved_trainer_arguments.json").read_text())
    checkpoint_state = verify_checkpoint(checkpoint, arguments["fp16"])
    require(checkpoint_state["global_step"] == step, "observed final checkpoint step")
    manifest = json.loads((ROOT / "bundle" / "manifest.json").read_text())
    result = {
        "status": "checkpoint_ready", "run_id": RUN_ID, "segment": settings["segment"],
        "completed_steps": step, "planned_steps": checkpoint_state["max_steps"], "epoch": checkpoint_state["epoch"],
        "manifest_sha256": exported["bundle_manifest_sha256"],
        "training_rows": len(manifest["train_ids"]), "validation_rows": len(manifest["validation_ids"]),
        "gpu": "Tesla T4", "versions": versions, "historical_worker_sha256": WORKER_PIN,
        "checkpoint_files": {name: sha(checkpoint / name) for name in checkpoint_files(checkpoint, arguments["fp16"])},
        "training_arguments": arguments,
        "evaluation_generation": exported["evaluation_generation"],
        "resume_step": settings["start_step"], "original_two_step_smoke_passed": True,
    }
    final = out / "full" / "receipt.json"
    if final.is_file():
        verified = json.loads(final.read_text())
        metrics = json.loads((out / "full" / "training.json").read_text())
        reload_result = json.loads((out / "full" / "reload.json").read_text())
        require(verified["passed"] and verified["dataset_manifest_sha256"] == result["manifest_sha256"]
                and verified["adapter_sha256"] == sha(out / "full" / "adapter" / "adapter_model.safetensors")
                and metrics["steps"] == step == state.max_steps, "completed adapter and step count")
        # Trainer's total loss tracker resets when the optimizer is restored.
        # The recorded per-step loss history spans all parts of the run.
        logs = {row["step"]: row["loss"] for row in metrics["log_history"] if "loss" in row}
        require(set(logs) == set(range(1, step + 1)), "complete training loss log")
        generation_path = ROOT / "evaluation_generation.json"
        core.write_json(generation_path, exported["evaluation_generation"])
        result.update(status="ready_for_evaluation", adapter_sha256=verified["adapter_sha256"],
                      adapter_path=str((out / "full" / "adapter").relative_to(WORK)),
                      selected_checkpoint=checkpoint.name, validation_loss=metrics["validation"]["eval_loss"],
                      evaluation_generation_path=str(generation_path.relative_to(WORK)),
                      mean_logged_step_training_loss=sum(logs.values()) / step,
                      reload_passed=True, reload_weights_equal=reload_result["weights"]["equal"],
                      reload_generated_tokens_equal=reload_result["comparison"]["generated_tokens_equal"])
    # Keep only the most recent resumable checkpoint and the verified adapter.
    for path in paths:
        if path != checkpoint:
            shutil.rmtree(path)
    shutil.rmtree(out / "smoke" / "checkpoints", ignore_errors=True)
    core.write_json(RECEIPT, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        run(json.loads(sys.argv[1]))
    except Exception as error:
        frames = traceback.extract_tb(error.__traceback__)
        RECEIPT.write_text(json.dumps({"status": "failed", "run_id": RUN_ID, "error": type(error).__name__,
                                      "locations": [f"{Path(frame.filename).name}:{frame.lineno}" for frame in frames]}))
        raise SystemExit(1) from None
