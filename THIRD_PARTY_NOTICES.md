# Third-party notices

The [MIT License](LICENSE) covers the original code in this repository. Third-party components retain their original licenses and copyright notices. The project license does not cover model weights, datasets or videos.

- W-WAM is adapted from [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX), a JAX/Flax NNX implementation. See the [action expert changes](docs/experiments.md#action-expert-design) and the [FastWAM-JAX MIT license](notices/FastWAM-JAX.txt).
  We retain the [additional MIT notice](notices/FastWAM.txt) distributed with [FastWAM-JAX's third-party notices](https://github.com/iPPLab/FastWAM-JAX/blob/54e1ad264eedae85472edda3ddd159557fc46a00/THIRD_PARTY_NOTICES.md).
- The Qwen3-VL text and vision operators are a JAX adaptation of the [Transformers implementation](https://github.com/huggingface/transformers/tree/v5.14.1/src/transformers/models/qwen3_vl). Copyright 2025 The Qwen Team and The HuggingFace Inc. team. The [Apache License 2.0](notices/Apache-2.0.txt) applies to the upstream code. The tokenizer and processor are loaded through the installed Transformers distribution.
- [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) informed the prefix mask and action flow conventions. See the [Apache License 2.0](notices/Apache-2.0.txt).

The simulators, evaluation helper, datasets and pretrained weights referenced in the documentation are obtained separately. Their own licenses and terms apply.
