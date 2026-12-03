# Intern-S2-Preview 36B FP8 long-context recipe on one GB10

The [original vLLM model recipe](https://github.com/vllm-project/vllm/blob/c45b659681b0b470d92b3496183b4ef83f805597/recipes/models/internlm/Intern-S2-Preview.yaml) asks for a 512,000-token context. The original and corrected commands were checked against the actual BF16 and FP8 model configurations using vLLM 0.34.0. The original commands were rejected with a derived maximum of 262,144 for both. Setting the text config’s `max_position_embeddings` to 512,000 allowed both to initialize in the native model configuration check. The YaRN factor and original training length stay at 4.0 and 262,144. The [one-line recipe change](https://github.com/bojiang-li/vllm/compare/c45b659681b0b470d92b3496183b4ef83f805597...c705afee85683e5b735292c50b5ec213ba9bd18e) is on the contributor’s fork.

The GPU experiment loaded the [official FP8 checkpoint](https://huggingface.co/internlm/Intern-S2-Preview-FP8/tree/c7a82dbb395728279411dc0aa2b11b75428f09b4). The 11 safetensors shards were verified against their Hub checksums, and 3,203 tensor names were checked against the index. The configuration controls for the two separate 397B variants are in [measurements.json](measurements.json).

## Measured requests

| Input tokens | Distinct source documents | Output tokens | First visible text, s | Total, s | Expected digits | Exact answer after trimming |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1,025 | 1 | 5 | 2.28 | 2.43 | 6183 | yes |
| 266,241 | 69 | 5 | 244.17 | 244.33 | 5824 | yes |
| 509,953 | 158 | 5 | 816.13 | 816.36 | 7194 | yes |

The needle was a four-digit receipt at the beginning of each prompt. A different receipt appeared immediately before the question. Each request used a separate cache salt, greedy sampling, a 24-token output ceiling and the checkpoint’s chat template with thinking disabled. The OpenAI-compatible completions stream reported HTTP 200, a final usage record with the exact input count, and the terminal SSE event for each row. Each row measures one fixed retrieval prompt.

## Reproduce

Use one NVIDIA GB10 and `vllm/vllm-openai@sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16`. The run used the language-model-only path with TP=1, BF16 compute, eager execution, 4,096-token prefill chunks, one running sequence, Triton attention and Triton GDN prefill. The configured KV allocation was 22 GiB and the KV dtype option was `auto`. The recipe’s published TP=2 was adapted for this single-device run. Model loading and decoding used the pinned container. Results from other hardware can differ.

In a directory mounted as `/job`, put the pinned FP8 checkpoint at `weights-c7a82dbb` and the `docs` tree from [this Dynamo revision](https://github.com/ai-dynamo/dynamo/tree/f4936d766ee03e38394ee15e04910979a229f091/docs) at `public-manual/docs`. Run `python3 /job/build_long_inputs.py` inside the container. This generates the three input files and their SHA256 digests using the checkpoint tokenizer. Start vLLM with the settings above and the corrected recipe’s HF overrides, serving the local FP8 checkpoint as `interns2` at port 8460. Create an empty `/job/myrun` directory and run the three requests separately.

```sh
python3 /job/long_request.py myrun short
python3 /job/long_request.py myrun over_native
python3 /job/long_request.py myrun near_limit
```

The JSON includes ready time, the sampled minimum available host memory and the text returned by each completed request. The summary omits raw startup logs.

See the [paired LongBench v2 tasks](longbench-v2/README.md) for full-document, capped and question-only inputs.
