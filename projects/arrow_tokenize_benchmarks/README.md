# Arrow tokenize benchmarks

## Comparing v1.0.2 (tokenizers v0.21.1) against v2.0 (tokenizers 1.0.0-rc.2)

| Tokenizer | Threads | v1.0.2 time | v1.0.2 speed | v2.0.0 time | v2.0.0 speed | Speedup |
|---|---|---:|---:|---:|---:|---:|
| BERT WordPiece | 1 | 47.7 s | 1.42M tok/s | 8.05 s | 8.40M tok/s | 5.93× |
| BERT WordPiece | default pool | 5.46 s | 12.4M tok/s | 0.692 s | 97.7M tok/s | 7.89× |
| DeepSeek V4 BPE | 1 | 64.3 s | 1.05M tok/s | 1.08 s | 62.2M tok/s | 59.3× |
| DeepSeek V4 BPE | default pool | 30.6 s | 2.21M tok/s | 0.148 s | 455M tok/s | 206× |


This table is the result of running `ArrowTokenizer.tokenize` on an Apple M4 Max processor. The input is the first 100,000 documents of [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) config `sample-10BT`, split `train`. These 100,000 documents weigh ~300MB UTF-8 bytes (309,203,678 bytes) uncompressed.


Run it yourself:

```shell
python projects/arrow_tokenize_benchmarks/bench_fineweb.py run \
  --baseline-python /path/to/arrow-tokenize-1.0.2/python \
  --output projects/arrow_tokenize_benchmarks/results/fineweb_sample_10bt.json
```

Details:

- BERT (`google-bert/bert-base-uncased`) is used as a WordPiece tokenizer example
- DeepSeek V4 (`deepseek-ai/DeepSeek-V4-Flash`) is used as a BPE tokenizer example. 
- In these runs `add_special_tokens` is false.
- The timer covers `tokenize` only, and a one-row warmup and fresh process are used.
- For the single-thread test, we set `RAYON_NUM_THREADS=1`.

## tokenizers 1.0.0-rc.3 `encode_batch`

Same 100,000 documents, `add_special_tokens` false, Apple M4 Max. `ArrowTokenizer` here is arrow-tokenize 2.0.0 built on the tokenizers crate 1.0.0-rc.3. The competitor is `Tokenizer.encode_batch` from the tokenizers 1.0.0-rc.3 wheel, followed by reading each `Encoding.ids_array`. Token-id hashes match (`b84c5cda…` for BERT, `9e3c5370…` for DeepSeek V4).

The 1.0 Python API sizes its own pool from `available_parallelism`. `RAYON_NUM_THREADS` applies to `ArrowTokenizer` and does not change this path, so `encode_batch` is one column. The v1-versus-v2 table above is the 1.0.0-rc.2 build; this table is a separate run.

| Tokenizer | Arrow 1 thread | Arrow default pool | encode_batch + ids_array | encode | ids_array copy | vs Arrow default pool |
|---|---:|---:|---:|---:|---:|---:|
| BERT WordPiece | 7.42 s, 9.11M tok/s | 0.674 s, 100M tok/s | 0.633 s, 107M tok/s | 0.591 s | 0.043 s | 1.06× |
| DeepSeek V4 BPE | 1.04 s, 65.1M tok/s | 0.160 s, 423M tok/s | 0.286 s, 236M tok/s | 0.247 s | 0.040 s | 0.56× |

On DeepSeek V4 the `ids_array` copy is 0.040 s. The encode call itself is 0.247 s, 274M tok/s, beside Arrow's 423M tok/s on the default pool.

```shell
python projects/arrow_tokenize_benchmarks/bench_fineweb.py run \
  --encode-batch-python /path/to/python-with-tokenizers-1.0.0-rc.3 \
  --output projects/arrow_tokenize_benchmarks/results/fineweb_sample_10bt_encode_batch.json
```

