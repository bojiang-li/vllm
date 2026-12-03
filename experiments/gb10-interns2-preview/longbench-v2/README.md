# Two real LongBench v2 tasks on one GB10

The [official LongBench v2 dataset](https://huggingface.co/datasets/zai-org/LongBench-v2/tree/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9) contains long-document multiple-choice tasks. This run used the authors’ [direct-answer template](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot.txt) and [extract_answer grader](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/pred.py). It compares six real requests using the [same 36B FP8 checkpoint and corrected recipe](../README.md).

We chose one financial multi-document task and one table QA task by source ID and input length before scoring any model output. The selection script considered contexts with 800,000 to 1,800,000 characters. It chose the first sorted ID with 265,000 to 385,000 input tokens. The table candidates all exceeded that range, so we took the first sorted ID between 385,000 and 500,000. The two cases illustrate a deployment scenario and do not estimate accuracy on the full benchmark.

| Task | Context supplied | Input tokens | Gold | Grader choice | Correct | First visible text, s |
| --- | --- | ---: | --- | --- | --- | ---: |
| Financial | question and choices only | 143 | D | unparsed | no | 0.20 |
| Financial | first and last 131,008 tokens | 262,016 | D | unparsed | no | 241.15 |
| Financial | complete source document | 276,228 | D | A | no | 261.63 |
| Table QA | question and choices only | 215 | B | C | no | 0.17 |
| Table QA | first and last 131,008 tokens | 262,016 | B | C | no | 239.37 |
| Table QA | complete source document | 425,569 | B | C | no | 583.22 |

Each request used fresh cache salt, greedy decoding, a 128-token output budget and the checkpoint’s non-thinking chat format. The capped condition retained 262,016 wire token IDs and kept the question and choices. The question-only condition used the same template with an empty document. The full and capped conditions used the same YaRN configuration, which holds position scaling constant across conditions. The output JSON includes native usage, stream termination, timing and full input digests. Dataset text is available from the original publisher.

Reproduce on the hardware and engine settings in the [primary report](../README.md). Place the pinned source data at `/job/longbench-public/data.json` and the official `0shot.txt` and `pred.py` at `/job/longbench-public/`. Run `prepare_longbench.py` there, with the checkpoint directory available at `/job/weights-c7a82dbb`. Start the model as `interns2`, create a result directory `/job/myrun`, then invoke the six requests in measured order.

```sh
python3 /job/longbench_request.py myrun 0 question
python3 /job/longbench_request.py myrun 1 question
python3 /job/longbench_request.py myrun 0 full
python3 /job/longbench_request.py myrun 0 capped
python3 /job/longbench_request.py myrun 1 capped
python3 /job/longbench_request.py myrun 1 full
```
