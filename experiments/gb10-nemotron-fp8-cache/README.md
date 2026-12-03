# Nemotron Lightning 30B decode on one GB10

The December 3 nightly matched or exceeded v0.28.0 single-request decode on this DGX Spark. Both managed-cache starts and the same-nightly legacy-cache control selected cuDNN at small M. These runs establish recovery for the tested stack. Identifying the change that first restored throughput would require testing intermediate versions. [Original issue and historical GB10 measurements](https://github.com/vllm-project/vllm/issues/59770)

| Image and FlashInfer cache at startup | Single request, median (range), tok/s | 8 requests, aggregate tok/s | FP8 fallback log lines | CUDA kernel events |
| --- | ---: | ---: | ---: | ---: |
| v0.28.0, empty | 77.76 (77.43–78.12) | 278.44 | 0 | 17,689 |
| Nightly, managed, empty | 80.85 (79.21–80.98) | 289.49 | 0 | 16,227 |
| Nightly, managed, persisted | 79.74 (79.64–79.89) | 290.74 | 0 | 16,227 |
| Nightly, legacy, empty | 79.52 (78.98–79.67) | 323.00 | 0 | 16,227 |

Each single-request result uses five measured requests after one warmup. Each concurrent result uses one eight-request batch of 128 tokens per request, timed end to end. A separate 32-token request produced the CUDA trace after timed measurements. The eight-request column describes those batches only.

The managed cache held 42 FP8 entries before restart, across two linear shapes. The Mamba input projection with K=2688 and N=10304 recorded `CudnnFp8GemmRunner` at M=1, 2, 4, 8 and 16. The warm server logged managed-cache hits and reused the entries. The nightly legacy control wrote 42 configurations to its own initially empty rank file. All four traces include native cuDNN matrix multiplication kernels. The reported warning is the literal FlashInfer message `No tuned config covers fp8_gemm`. [Single-rank managed-cache change](https://github.com/vllm-project/vllm/pull/55671)

## Reproduction details

* NVIDIA GB10, SM121, driver 580.178.04, one GPU. Each server used the same ten Cortex-X925 CPU cores. There were no other GPU compute processes when a trial started.
* The checkpoint came from NVIDIA at revision `e8f3c7c4de75ad84fe1bcef95d38eca76214480b`. All 52 safetensors shards were hash verified. [NVIDIA checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/e8f3c7c4de75ad84fe1bcef95d38eca76214480b)
* The historical arm used vLLM 0.28.0, FlashInfer 0.6.16.post3, cuDNN 9.20.0.48 and PyTorch 2.13.0+cu130. The newer arms used vLLM 0.35.0rc1.dev111+g3d7020db2, FlashInfer 0.7.6, cuDNN 9.24.0.43 and PyTorch 2.14.0. Both official ARM64 image digests and installed source hashes are in the results. [Nightly vLLM commit](https://github.com/vllm-project/vllm/commit/3d7020db2ea8e435eee38150c48bb758d9e34749)
* Use the original issue's single-rank command with the downloaded target model. Keep Marlin MoE, FlashInfer Mamba, BF16 KV, maximum length 262144, maximum sequences 32, batched tokens 8192, GPU utilization 0.7, chunked prefill, prefix caching and fastsafetensors. Keep `--mamba-cache-mode=align` on v0.28.0. The nightly removed this flag and used its native checkpoint retention default. Use a newly empty `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` for each cold arm and reuse the first managed directory on the warm arm. The nightly arms shared compilation caches. All runs used regular decoding without a draft model.
* Use the issue reporter's unmodified streaming client with `--greedy --max-tokens 512 --warmup 1 --runs 5`. Every request has a fresh UUID prefix. The client counts reasoning and answer deltas. Decode rate is 511 divided by seconds from the first to the last generated delta. The input prompt and client hashes are in the results. [Benchmark client](https://gist.github.com/macayaven/53ce5072020dcd3943ea0e40a45e89d6)
* For the same-nightly legacy control, prepend `return False` to `use_flashinfer_autotune_v2` in `vllm/model_executor/warmup/flashinfer_autotune_cache.py` in a disposable container. Leave FlashInfer, model weights, CUDA libraries and all other vLLM code unchanged. The server log confirms it selects the per-rank JSON file. This switch exists only in the experiment.

Run `python3 check_results.py` in this directory to recompute the medians and check the per-request token counts, cache winners and trace totals. [Measurements](results.json)
