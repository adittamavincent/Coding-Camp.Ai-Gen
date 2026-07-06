from __future__ import annotations

import inspect
from typing import Any


def build_sft_trainer(
    *,
    sft_trainer_cls: Any,
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Any,
    training_args: Any,
    max_seq_length: int,
) -> Any:
    signature = inspect.signature(sft_trainer_cls.__init__)
    params = signature.parameters
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    if "dataset_text_field" in params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in params:
        trainer_kwargs["max_seq_length"] = max_seq_length
    if "dataset_num_proc" in params:
        trainer_kwargs["dataset_num_proc"] = 2
    if "packing" in params:
        trainer_kwargs["packing"] = False
    if "processing_class" in params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        trainer_kwargs["tokenizer"] = tokenizer

    while True:
        try:
            return sft_trainer_cls(**trainer_kwargs)
        except TypeError as exc:
            msg = str(exc)
            if "unexpected keyword argument" not in msg:
                raise
            bad_key = msg.split("'")[-2]
            if bad_key not in trainer_kwargs:
                raise
            print(f"Drop unsupported SFTTrainer arg: {bad_key}")
            trainer_kwargs.pop(bad_key)
