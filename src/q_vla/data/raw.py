from pathlib import Path

import numpy as np
from PIL import Image


def process_record(
    processor,
    record,
    base_dir,
    *,
    supervised=False,
    decoded_images=None,
    camera_roles=None,
    resize_images=True,
    rescale_images=None,
):
    images = list(decoded_images) if decoded_images is not None else []
    if decoded_images is None:
        for name in record.get("images", []):
            with Image.open(Path(base_dir) / name) as image:
                images.append(image.convert("RGB"))
    prompt = record["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty instruction")
    if camera_roles is not None and len(camera_roles) != len(images):
        raise ValueError("camera roles must match image count")
    content = []
    for i in range(len(images)):
        if camera_roles is not None:
            content.append({"type": "text", "text": f"Camera: {camera_roles[i]}\n"})
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    marker = "__INSTRUCTION_SPAN__"
    while marker in prompt:
        marker += "_"
    marked = processor.apply_chat_template(
        [{"role": "user", "content": content[:-1] + [{"type": "text", "text": marker}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    before, separator, after = marked.partition(marker)
    if not separator or prefix != before + prompt + after:
        raise ValueError("Chat template must preserve a single instruction text span")
    image_options = {"do_resize": resize_images}
    if rescale_images is not None:
        image_options["do_rescale"] = rescale_images
    processed = processor(text=[prefix], images=images or None, return_tensors="np", **image_options)
    expanded = prefix
    expanded_before = before
    merge = processor.image_processor.merge_size**2
    for grid in processed.get("image_grid_thw", []):
        replacement = marker * (int(np.prod(grid)) // merge)
        expanded = expanded.replace(processor.image_token, replacement, 1)
        expanded_before = expanded_before.replace(processor.image_token, replacement, 1)
    expanded = expanded.replace(marker, processor.image_token)
    expanded_before = expanded_before.replace(marker, processor.image_token)
    encoded = processor.tokenizer(expanded, return_offsets_mapping=True, add_special_tokens=False)
    if not np.array_equal(encoded["input_ids"], processed["input_ids"][0]):
        raise ValueError(
            "Processor/tokenizer token alignment differs; cannot identify instruction span"
        )
    start = len(expanded_before)
    end = start + len(prompt)
    special = set(processor.tokenizer.all_special_ids)
    processed["text_mask"] = np.asarray(
        [
            b > start and a < end and (token not in special)
            for token, (a, b) in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True)
        ],
        dtype=bool,
    )
    if not processed["text_mask"].any():
        raise ValueError("Instruction must contain at least one non-special token")
    if not supervised:
        return processed
    answer = record.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("VLM SFT records require a nonempty answer")
    complete = processor.apply_chat_template(
        messages + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}],
        tokenize=False,
        add_generation_prompt=False,
    )
    full = processor(text=[complete], images=images or None, return_tensors="np", **image_options)
    n = processed["input_ids"].shape[1]
    if not np.array_equal(full["input_ids"][0, :n], processed["input_ids"][0]):
        raise ValueError("SFT chat template prefix is not token-aligned with the answer")
    labels = full["input_ids"].copy()
    labels[:, :n] = -100
    labels[full["attention_mask"] == 0] = -100
    if not (labels != -100).any():
        raise ValueError("No supervised answer tokens")
    full["labels"] = labels
    return full
