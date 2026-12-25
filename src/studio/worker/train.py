"""Training worker. Runs as its own process, locally or on a rented GPU.

It knows nothing about the studio: it reads `job.json` plus data files from a working directory and
writes `events.jsonl`, `outputs.jsonl`, `adapter/` and finally `status.json`. Both compute backends
rely on exactly that contract, so this file must not import anything from the `studio` package.
"""

import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

WORKDIR = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

# Only used when a model ships without a chat template (most "base" models).
PLAIN_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}{{ m['content'] + '\n\n' }}"
    "{% elif m['role'] == 'user' %}{{ 'User: ' + m['content'] + '\n' }}"
    "{% else %}{{ 'Assistant: ' + m['content'] + eos_token + '\n' }}{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}"
)


def emit(kind, **data):
    line = json.dumps({"ts": time.time(), "type": kind, **data})
    with open(WORKDIR / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(state, error=None):
    tmp = WORKDIR / "status.json.tmp"
    tmp.write_text(json.dumps({"state": state, "error": error, "ts": time.time()}))
    os.replace(tmp, WORKDIR / "status.json")


def read_jsonl(name):
    path = WORKDIR / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def merge_system(messages):
    """Fold system messages into the first user turn, for templates that reject a system role."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    rest = [dict(m) for m in messages if m["role"] != "system"]
    if system and rest:
        rest[0]["content"] = system + "\n\n" + rest[0]["content"]
    return rest


def pick_device(torch):
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(job):
    from transformers import AutoTokenizer

    # An earlier version's adapter folder carries the tokenizer it was trained with.
    adapter = job.get("init_adapter")
    source = job["base_model"]
    if adapter and (WORKDIR / adapter / "tokenizer_config.json").exists():
        source = str(WORKDIR / adapter)
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template:
        tok.chat_template = PLAIN_TEMPLATE
        emit("log", message="This model has no chat template, so a plain User/Assistant format is used.")
    probe = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    try:
        tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
        return tok, False
    except Exception:
        emit("log", message="This model does not accept system messages, so they are merged into the first user turn.")
        return tok, True


def load_model(job, torch, device):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {}
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs["device_map"] = {"": 0}
        if job.get("load_in_4bit", True):
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(job["base_model"], dtype=dtype, **kwargs)
    if device == "mps":
        model = model.to("mps")

    if job.get("init_adapter"):
        from peft import PeftModel, prepare_model_for_kbit_training

        if getattr(model, "is_loaded_in_4bit", False):
            model = prepare_model_for_kbit_training(model)
        model = PeftModel.from_pretrained(model, str(WORKDIR / job["init_adapter"]), is_trainable=True)
    return model


def progress_callback():
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            emit("stage", stage="training", total_steps=state.max_steps)

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            keep = {
                k: float(v)
                for k, v in logs.items()
                if k in ("loss", "eval_loss", "learning_rate", "grad_norm", "rewards/margins", "rewards/accuracies")
            }
            if keep:
                emit("metric", step=state.global_step, epoch=state.epoch, total_steps=state.max_steps, values=keep)

    return Progress()


def common_args(job, torch, device):
    use_cuda = device == "cuda"
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    args = dict(
        output_dir=str(WORKDIR / "checkpoints"),
        num_train_epochs=job["epochs"],
        max_steps=job.get("max_steps") or -1,
        learning_rate=job["learning_rate"],
        per_device_train_batch_size=job["batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=job["grad_accum"],
        gradient_checkpointing=use_cuda,
        max_length=job["max_length"],
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        seed=job.get("seed", 42),
        bf16=bf16,
        fp16=use_cuda and not bf16,
        dataloader_pin_memory=use_cuda,
    )
    if device == "cpu":
        args["use_cpu"] = True
    return args


def report_truncation(rows, tok, max_length, fields):
    """Examples over the limit are cut by the trainer, which would otherwise be silent."""
    too_long = 0
    for row in rows:
        longest = 0
        for field in fields:
            text = tok.apply_chat_template(row["prompt"] + row[field], tokenize=False)
            longest = max(longest, len(tok(text, add_special_tokens=False)["input_ids"]))
        too_long += longest > max_length
    if too_long:
        emit(
            "warning",
            message=f"{too_long} of {len(rows)} training examples are longer than the {max_length}-token limit "
            "and will be cut. Raise the limit if the endings matter.",
        )


def train_sft(job, model, tok, train_rows, val_rows, torch, device):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    report_truncation(train_rows, tok, job["max_length"], ["completion"])
    args = common_args(job, torch, device)
    if val_rows:
        args["eval_strategy"] = "epoch"
    # A model that already carries an adapter keeps training it; TRL rejects a second config.
    peft_config = None
    if not job.get("init_adapter"):
        peft_config = LoraConfig(
            r=job["lora_r"],
            lora_alpha=job["lora_alpha"],
            lora_dropout=job.get("lora_dropout", 0.0),
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**args),
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(val_rows) if val_rows else None,
        processing_class=tok,
        peft_config=peft_config,
        callbacks=[progress_callback()],
    )
    trainer.train()
    return trainer.model


def train_dpo(job, model, tok, pairs, torch, device):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    report_truncation(pairs, tok, job["max_length"], ["chosen", "rejected"])
    trainer = DPOTrainer(
        model=model,  # already has the parent run's adapter; TRL copies it as the frozen reference
        args=DPOConfig(beta=job["dpo_beta"], **common_args(job, torch, device)),
        train_dataset=Dataset.from_list(pairs),
        processing_class=tok,
        callbacks=[progress_callback()],
    )
    trainer.train()
    return trainer.model


def clean_output(text):
    return re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.S).strip()


def generate(model, tok, prompts, which, job, torch):
    """Greedy answers for held-out prompts, written as they are produced."""
    tok.padding_side = "left"
    batch_size = job.get("gen_batch_size", 4)
    with open(WORKDIR / "outputs.jsonl", "a", encoding="utf-8") as out:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            texts = [
                tok.apply_chat_template(p["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for p in batch
            ]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                ids = model.generate(
                    **enc,
                    max_new_tokens=job["max_new_tokens"],
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            new = ids[:, enc["input_ids"].shape[1] :]
            for p, row in zip(batch, new, strict=True):
                stopped = bool((row == tok.eos_token_id).any()) or len(row) < job["max_new_tokens"]
                text = clean_output(tok.decode(row, skip_special_tokens=True))
                out.write(json.dumps({"id": p["id"], "which": which, "text": text, "cut_off": not stopped}) + "\n")
            out.flush()
            emit("generated", which=which, done=min(start + batch_size, len(prompts)), total=len(prompts))


def main():
    job = json.loads((WORKDIR / "job.json").read_text())
    emit("stage", stage="loading")
    import torch
    from transformers import set_seed

    set_seed(job.get("seed", 42))
    device = pick_device(torch)
    name = torch.cuda.get_device_name(0) if device == "cuda" else {"mps": "Apple GPU", "cpu": "CPU"}[device]
    emit("log", message=f"Running on {name}, torch {torch.__version__}")

    tok, needs_merge = load_tokenizer(job)
    fix = merge_system if needs_merge else (lambda m: m)
    model = load_model(job, torch, device)

    if job["method"] == "sft":
        rows = [
            {"prompt": fix(r["prompt"]), "completion": [{"role": "assistant", "content": r["response"]}]}
            for r in read_jsonl("train.jsonl")
        ]
        val = [
            {"prompt": fix(r["prompt"]), "completion": [{"role": "assistant", "content": r["response"]}]}
            for r in read_jsonl("validation.jsonl")
        ]
        model = train_sft(job, model, tok, rows, val, torch, device)
    else:
        pairs = [
            {
                "prompt": fix(r["prompt"]),
                "chosen": [{"role": "assistant", "content": r["chosen"]}],
                "rejected": [{"role": "assistant", "content": r["rejected"]}],
            }
            for r in read_jsonl("pairs.jsonl")
        ]
        model = train_dpo(job, model, tok, pairs, torch, device)

    # Save before generating, so an inference problem never loses the trained weights.
    emit("stage", stage="saving")
    model.save_pretrained(str(WORKDIR / "adapter"), selected_adapters=["default"])
    tok.save_pretrained(str(WORKDIR / "adapter"))

    emit("stage", stage="answering")
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    prompts = [{"id": r["id"], "prompt": fix(r["prompt"])} for r in read_jsonl("prompts.jsonl")]
    generate(model, tok, prompts, "tuned", job, torch)
    if job.get("include_base"):
        wanted = set(job.get("base_ids", []))
        with model.disable_adapter():
            generate(model, tok, [p for p in prompts if p["id"] in wanted], "base", job, torch)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        if "out of memory" in str(exc).lower():
            message = "The GPU ran out of memory. Try a smaller batch size, a shorter token limit or a smaller model."
        emit("error", message=message)
        write_status("failed", message)
        sys.exit(1)
    emit("stage", stage="finished")
    write_status("finished")
