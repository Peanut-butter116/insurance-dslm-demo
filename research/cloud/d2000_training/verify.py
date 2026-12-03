"""Read back the completed D2000 adapter and receipt in a private CPU job."""
import hashlib
import json
import math
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/d2000_publication_receipt.json")
RUN_ID = "d2000-v4-ministral3b-d1000-recipe-t05"
BASE = "unsloth/Ministral-3-3B-Instruct-2512-bnb-4bit"
REVISION = "8491af399e7ad92759da849790a5f7e6c2fdfbc4"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run():
    [receipt_path] = list(INPUT.rglob("d2000_train_receipt.json"))
    receipt = read(receipt_path)
    assert receipt["status"] == "ready_for_evaluation" and receipt["run_id"] == RUN_ID
    assert receipt["reload_passed"] and receipt["reload_weights_equal"] and receipt["reload_generated_tokens_equal"]
    assert receipt["completed_steps"] == receipt["planned_steps"] == 410 and receipt["epoch"] == 2
    root = receipt_path.parent / RUN_ID
    model = root / "runs" / "ministral3b" / "full"
    adapter = model / "adapter"
    manifest = root / "bundle" / "manifest.json"
    assert sha(manifest) == receipt["manifest_sha256"]
    assert sha(adapter / "adapter_model.safetensors") == receipt["adapter_sha256"]
    assert read(adapter / "adapter_config.json")["base_model_name_or_path"] == BASE
    config = read(root / "config.json")
    assert config["models"]["ministral3b"]["id"] == BASE and config["models"]["ministral3b"]["revision"] == REVISION
    gen = read(root / "evaluation_generation.json")
    assert gen == config["evaluation"] == receipt["evaluation_generation"]
    assert gen["do_sample"] and gen["temperature"] == 0.5
    args = read(root / "exact_trainer_arguments.json")
    assert args["num_train_epochs"] == 2 and args["max_steps"] == -1
    assert args["bf16"] == receipt["training_arguments"]["bf16"]
    checkpoint = model / "checkpoints" / receipt["selected_checkpoint"]
    assert read(checkpoint / "COMPLETE.json") == {"step": 410, "complete": True}
    assert {name: sha(checkpoint / name) for name in receipt["checkpoint_files"]} == receipt["checkpoint_files"]
    training = read(model / "training.json")
    reload = read(model / "reload.json")
    assert training["steps"] == 410 and training["validation"]["eval_loss"] == receipt["validation_loss"]
    assert reload["weights"]["equal"]
    assertions = ("logits_within_original_tolerance", "top1_equal", "generated_tokens_equal",
                  "generated_text_equal", "generation_nonempty", "runtime_equal")
    assert all(reload["comparison"][item] for item in assertions)
    losses = {entry["step"]: entry["loss"] for entry in training["log_history"] if "loss" in entry}
    assert set(losses) == set(range(1, 411))
    assert all(math.isfinite(loss) for loss in losses.values())
    assert math.isclose(math.fsum(losses.values()) / 410, receipt["mean_logged_step_training_loss"])
    result = dict(receipt, publication_readback_passed=True,
                  reload_max_absolute_logit_delta=reload["comparison"]["max_absolute_difference"],
                  reload_mean_absolute_logit_delta=reload["comparison"]["mean_absolute_difference"],
                  reload_tensor_count=reload["weights"]["tensor_count"],
                  epoch_validation={str(row["epoch"]): row["eval_loss"]
                                    for row in training["log_history"] if "eval_loss" in row})
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "publication_readback_passed": True,
                      "steps": 410, "reload_tensor_count": result["reload_tensor_count"]}), flush=True)


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        OUTPUT.write_text(json.dumps(dict(status="failed", error=type(error).__name__,
                                          line=traceback.extract_tb(error.__traceback__)[-1].lineno)))
        raise SystemExit(1) from None
