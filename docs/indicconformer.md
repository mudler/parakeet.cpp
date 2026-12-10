# IndicConformer (22 Indian languages)

[ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
is AI4Bharat's 600M-parameter hybrid RNN-T + CTC model for the 22 scheduled
languages of India. It is a NeMo FastConformer, the same shape as
parakeet-tdt-0.6b (24 layers, d_model 1024, 8 heads, conv kernel 9, 8x
dw_striding subsampling, 80 mel bins), with a **multi-softmax** decoder: one
shared encoder, prediction net and CTC head, and one joint output layer per
language. One GGUF holds all 22 languages, and the language is chosen per
request with `--lang` / `target_lang`. The model is licensed MIT.

Languages: `as` `bn` `brx` `doi` `gu` `hi` `kn` `kok` `ks` `mai` `ml` `mni`
`mr` `ne` `or` `pa` `sa` `sat` `sd` `ta` `te` `ur`.

## Quick start

The HF repo is gated: accept its terms and download it (`hf download
ai4bharat/indic-conformer-600m-multilingual --local-dir <dir>`). The weights
are in `<dir>/assets` as ONNX graphs plus a TorchScript preprocessor; there is
no `.nemo` file, so the converter needs `onnx`, `torch` and `gguf` but not
NeMo.

```sh
pip install torch onnx gguf numpy      # torch: to read the preprocessor constants
python scripts/convert_indicconformer_to_gguf.py \
    --assets <dir>/assets --dtype f16 --output indicconformer-600m-f16.gguf
# --dtype f32|f16|q8_0; --default-lang ta bakes a default language in

parakeet-cli info indicconformer-600m-f16.gguf          # lists the languages
parakeet-cli transcribe --model indicconformer-600m-f16.gguf --input clip.wav --lang ta
parakeet-cli transcribe --model indicconformer-600m-f16.gguf --input clip.wav --lang ta --decoder ctc
parakeet-cli transcribe --model indicconformer-600m-f16.gguf --input clip.wav --lang hi --json
parakeet-cli transcribe --model indicconformer-600m-f16.gguf --input long.wav --lang ta \
    --vad --vad-model silero-vad-f16.gguf               # long audio, cut at pauses
```

The default decoder is RNN-T (`--decoder rnnt`, an alias of `tdt`, the
transducer head); `--decoder ctc` selects the CTC head. Without `--lang` the
model refuses with the list of codes, unless it was converted with
`--default-lang`.

From C, every `*_lang` function takes the language code:
`parakeet_capi_transcribe_path_lang`, `parakeet_capi_transcribe_pcm_lang`,
`parakeet_capi_transcribe_pcm_batch_lang`,
`parakeet_capi_transcribe_pcm_batch_json_lang`, and
`parakeet_capi_transcribe_path_json_lang` (text, word and token timestamps,
confidence). The functions without a language use the model default, which
is an error when the GGUF has none.

## How the model maps onto parakeet.cpp

The converter reads the ONNX initializers and recovers each NeMo `state_dict`
name from the node that consumes it (the exporter keeps the module path in
the node name, e.g. `/layers.0/self_attn/linear_q/MatMul`). The encoder, CTC
head, prediction net and joint projections then load through the ordinary
code paths. Five things differ from a stock NeMo Parakeet checkpoint, each
recorded in the GGUF:

| Difference | Reference behaviour | GGUF |
| --- | --- | --- |
| Per-language output layers | `joint.joint_net[-1]` is a `ModuleDict` of `Linear(640, 257)`, one per language | tensors `joint.joint_net.2.<lang>.{weight,bias}`; keys `parakeet.multilang.present`, `.languages`, `.token_ids`, `.default_lang` |
| Per-language CTC | one global `Conv1d(1024, 5633)`, masked to the language's 256 tokens + blank before the log-softmax | `ctc_decoder.decoder_layers.0.*` kept whole; the rows come from `parakeet.multilang.token_ids` |
| First prediction step | the reference feeds embedding row 256, not NeMo's zero SOS vector | `parakeet.decoder.sos_id = 256` |
| STFT padding | `torch.stft(..., pad_mode="reflect")` (older NeMo) | `parakeet.preprocessor.pad_mode = "reflect"` |
| Valid mel frames | `floor(samples / hop) + 1`: every STFT frame counts in the per-feature mean/std, and the last one is not zeroed or masked in the subsampling | `parakeet.preprocessor.seq_len_plus_one = true` |

The exporter folded each conv module's BatchNorm into the depthwise conv. The
converter writes the folded weights as `conv.depthwise_conv.{weight,bias}` and
an identity BatchNorm (`weight 1, bias 0, mean 0, var 1 - 1e-5`, so
`1/sqrt(var + eps)` is exactly 1 in float32).

### Decoding in the language's own space

Each language owns 256 of the 5632 global tokens (a contiguous block) plus the
shared blank. Decoding for language `l` runs in a 257-class space: local id
`i < 256` is global id `token_ids[l][i]`, local id 256 is blank
(`parakeet.vocab_size = parakeet.blank_id = 256`).

- RNN-T: `pk::Joint` is built once per language with that language's output
  layer (`Model::DecoderObjects` holds one per language). The prediction net is
  fed the **local** ids, as the network was trained. Feeding global ids gives
  garbage, which is how the semantics were checked (the RNN-T output with local
  ids agrees with the independent CTC head to 0 to 5 words per clip; with
  global ids and a zero SOS it is unreadable).
- CTC: `CTCDecoder(loader, lang)` gathers the language's 257 rows of the
  global head (`ggml_get_rows` on weight and bias) before the matmul, so the
  log-softmax runs over the same 257 classes as the reference.
- Pieces: `parakeet.tokenizer.pieces` holds the 5632 global pieces; the loader
  builds each language's 256 pieces from `token_ids`.

Token ids in JSON output and in `pk::Transcription::tokens` are local ids.
`Model::transcribe_pcm_ctc_logits` returns `[T, 257]` for the language.

AI4Bharat's NeMo fork (`nemo-v2` branch) feeds NeMo's zero vector at the first
step, not row 256. The GGUF follows the HF reference that the published
assets ship with. A file converted with `sos_id` removed (or `-1`) would follow
the fork.

## Parity

Reference: `scripts/indicconformer_reference.py`, which runs the released
assets (TorchScript preprocessor + ONNX graphs) exactly as the HF
`model_onnx.py` wrapper does, on CPU, with greedy RNN-T (max 10 symbols per
frame) and greedy CTC. Test audio: ten Tamil recordings, 8 to 14 s each (110 s
in total, 48 kHz MP3 decoded to 16 kHz mono; not part of the repository).

Stage parity, F32 GGUF on CPU (`tests/dump_encoder` against the reference
`--dump`):

| Stage | Max abs difference | Note |
| --- | --- | --- |
| log-mel (80 x T) | 7e-5 | |
| encoder output (1024 x T/8) | 4e-4 | per-frame cosine >= 0.9999998 on every frame |

Token parity, all ten clips (152 RNN-T words, 155 CTC words):

| GGUF | Size | CPU RNN-T | CPU CTC | CUDA RNN-T | CUDA CTC |
| --- | --- | --- | --- | --- | --- |
| F32 | 2.51 GB | identical ids | identical ids | identical ids | identical ids |
| F16 | 1.45 GB | identical ids | identical ids | identical ids | identical ids |
| Q8_0 | 0.95 GB | 1 word differs | 1 word differs | identical ids | identical ids |
| Q6_K | 0.82 GB | 1.3% words differ | 4.5% | 3.3% | 1.9% |
| Q5_K | 0.75 GB | 2.0% | 5.2% | 2.6% | 5.8% |
| Q4_K | 0.69 GB | 9.2% | 6.5% | 7.2% | 9.7% |

"Words differ" is the word error rate against the reference transcript, not
against a human transcript. Use F16, or Q8_0 when memory matters. The K-quants
change the output noticeably on this model.

The other language heads were checked by decoding the same Tamil audio with
`--lang as`, `hi`, `ml`, `ur`, `sat` and `brx` (the text is meaningless, but
the reference produces the same meaningless text): token ids identical for
every head, RNN-T and CTC.

## Speed and memory

Ten clips, 110 s of audio, model loaded once (`parakeet-cli bench`), against
the reference pipeline with the same greedy loop (prediction-net output cached
between emissions). CPU: AMD Ryzen 5 9600X (6 cores, 12 threads, AVX-512), 8 threads for both. GPU: RTX
3080 Ti, ONNX Runtime 1.22 CUDA provider for the reference (its TorchScript
mel stays on CPU).

| Engine | Device | ms per clip | RTFx | Peak RSS |
| --- | --- | --- | --- | --- |
| ONNX reference | CPU | 327 | 34 | 2.9 GB |
| parakeet.cpp F32 | CPU | 289 | 38 | |
| parakeet.cpp F16 | CPU | 221 | 50 | 1.5 GB |
| parakeet.cpp Q8_0 | CPU | 312 | 35 | 1.0 GB |
| ONNX reference | CUDA | 56 | 196 | |
| parakeet.cpp F32 | CUDA | 43 | 257 | |
| parakeet.cpp F16 | CUDA | 39 | 282 | |

## Tests

- `test_indicconformer_unit` (model-independent): reflect and constant STFT
  padding, language resolution and its errors.
- `test_transcribe_indicconformer` (label `model`): RNN-T and CTC token ids
  against the reference for every clip of a manifest, batched == single clip,
  the CTC log-prob width, language errors, `transcribe_path_json_lang`, and
  that `stream_begin` refuses the model. Skips (77) unless both are set:

```sh
python scripts/indicconformer_reference.py --assets <dir>/assets --lang ta \
    --tsv /tmp/indic_ref.tsv clip1.wav clip2.wav > /tmp/indic_ref.jsonl
PARAKEET_TEST_GGUF_INDIC=indicconformer-600m-f16.gguf \
PARAKEET_TEST_INDIC_REF=/tmp/indic_ref.tsv \
    ctest --test-dir build -R indicconformer --output-on-failure
# quantized files: PARAKEET_TEST_INDIC_TOL=4 (token edit distance per decode)
```

## Limits

- Offline only. The model is not cache-aware, so `--stream` and
  `parakeet_capi_stream_*` refuse it, and it cannot be the ASR of `scene`.
  Long audio works through `--vad` (Silero or another external detector).
- No TDT durations and no N-best (TDT only).
- One language per request (per batch, for the batch functions). There is
  no language identification.
- Validated against the HF ONNX reference on Tamil audio only. No word error
  rate against human transcripts is reported here.
- The per-language `indicconformer_stt_<lang>_hybrid_ctc_rnnt_large` `.nemo`
  checkpoints (AI4Bharat's NeMo fork) were not converted.
