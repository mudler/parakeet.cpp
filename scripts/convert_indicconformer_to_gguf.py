#!/usr/bin/env python3
"""Convert AI4Bharat IndicConformer (ai4bharat/indic-conformer-600m-multilingual)
to a parakeet.cpp GGUF.

The checkpoint is released only as ONNX graphs plus a TorchScript preprocessor
(the `assets/` folder of the HF repo), not as a `.nemo` file, so this converter
needs no NeMo. It reads:

  assets/preprocessor.ts        NeMo AudioToMelSpectrogramPreprocessor (scripted)
  assets/encoder.onnx           FastConformer encoder (24 x 1024, 8 heads, k=9)
  assets/ctc_decoder.onnx       global CTC head, 22 x 256 tokens + blank = 5633
  assets/rnnt_decoder.onnx      prediction net (embedding 5633 x 640, 2-layer LSTM)
  assets/joint_{enc,pred}.onnx  joint projections
  assets/joint_post_net_<l>.onnx  one 640 -> 257 output layer per language
  assets/vocab.json             per-language pieces (256 + a blank placeholder)
  assets/language_masks.json    per-language mask over the 5633 CTC outputs

and writes one GGUF that holds every language. Tensor names follow the NeMo
state_dict the ONNX graphs were exported from: the exporter keeps the module
path in each node name (`/layers.0/self_attn/linear_q/MatMul`), and the
converter recovers the name from the node that consumes each initializer.
Two things are not verbatim and are rebuilt here:

* BatchNorm. The exporter folded each conv module's BatchNorm into its
  depthwise conv. The folded weight and bias are written as
  `conv.depthwise_conv.{weight,bias}` and an identity BatchNorm (weight 1,
  bias 0, mean 0, var 1 - eps) is written so the existing conv module applies
  it unchanged.
* Language heads. AI4Bharat's NeMo fork keeps the per-language output layers
  in a ModuleDict at the end of `joint.joint_net`; they are written as
  `joint.joint_net.2.<lang>.{weight,bias}`.

Language metadata (`parakeet.multilang.*`) records, for each language, the 257
global token ids it owns (256 tokens + the global blank). Decoding runs in the
language's own 257-class space: blank = 256, and the prediction net is fed the
language-local ids (that is how the network was trained; feeding global ids
gives garbage). The first prediction step uses embedding row
`parakeet.decoder.sos_id` (256, as the HF reference does) instead of NeMo's
zero vector.

The featurizer follows an older NeMo: the STFT pads by reflection
(`parakeet.preprocessor.pad_mode = "reflect"`) and every STFT frame is valid,
floor(samples / hop) + 1 (`parakeet.preprocessor.seq_len_plus_one`), so the
last frame takes part in the per-feature normalisation and is not zeroed.

    python scripts/convert_indicconformer_to_gguf.py \
        --assets /path/to/indic-conformer-600m-multilingual/assets \
        --output models/indicconformer-600m-multilingual-f16.gguf --dtype f16

See docs/indicconformer.md.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

try:
    import gguf
    import onnx
    from onnx import numpy_helper
    import torch
except ImportError as e:  # pragma: no cover - env guard
    print(f"converter: missing dependency: {e} (needs gguf, onnx, torch)", file=sys.stderr)
    print("PARAKEET_CONVERT_DEPS_MISSING", file=sys.stderr)
    sys.exit(2)

BN_EPS = 1e-5
SOS_ID = 256  # embedding row the HF reference feeds as the first token

# Linear weights read through ggml_mul_mat only (same subset of the allowlist in
# convert_parakeet_to_gguf.py that applies to a FastConformer hybrid). The
# language heads, CTC head, LSTM and everything else stay F32.
_QUANTIZABLE_RE = [re.compile(p) for p in (
    r"^encoder\.layers\.\d+\.feed_forward[12]\.linear[12]\.weight$",
    r"^encoder\.layers\.\d+\.self_attn\.linear_(q|k|v|out|pos)\.weight$",
    r"^encoder\.pre_encode\.out\.weight$",
    r"^joint\.(enc|pred)\.weight$",
)]


def should_quantize(name, ne, dtype):
    if dtype == "f32" or not any(rx.match(name) for rx in _QUANTIZABLE_RE):
        return None
    if len(ne) < 2 or ne[0] < 32 or ne[1] < 32:
        return None
    if dtype == "f16":
        return gguf.GGMLQuantizationType.F16
    if dtype == "q8_0" and ne[0] % 32 == 0:
        return gguf.GGMLQuantizationType.Q8_0
    return None


def load_onnx(assets, name):
    # External data is resolved relative to the real directory (onnx refuses
    # paths through a symlinked folder).
    return onnx.load(os.path.join(assets, f"{name}.onnx"))


def initializers(model):
    return {i.name: numpy_helper.to_array(i).astype(np.float32, copy=False)
            for i in model.graph.initializer}


def module_path(node_name):
    """'/layers.0/self_attn/linear_q/MatMul' -> 'layers.0.self_attn.linear_q'."""
    parts = [p for p in node_name.split("/") if p]
    return ".".join(parts[:-1])


def encoder_tensors(assets):
    m = load_onnx(assets, "encoder")
    inits = initializers(m)
    out = {}
    for node in m.graph.node:
        for idx, inp in enumerate(node.input):
            if inp not in inits or not inp.startswith("onnx::"):
                continue
            path = module_path(node.name)
            if node.op_type == "MatMul":
                out[f"encoder.{path}.weight"] = inits[inp].T  # [in,out] -> torch [out,in]
            elif node.op_type == "Conv":
                out[f"encoder.{path}.{'weight' if idx == 1 else 'bias'}"] = inits[inp]
            else:
                raise RuntimeError(f"unexpected anonymous initializer {inp} on {node.name} ({node.op_type})")
    for name, arr in inits.items():
        if not name.startswith("onnx::"):
            out[f"encoder.{name}"] = arr
    n_layers = 1 + max(int(k.split(".")[2]) for k in out if k.startswith("encoder.layers."))
    d_model = out["encoder.layers.0.norm_out.weight"].shape[0]
    for i in range(n_layers):
        p = f"encoder.layers.{i}.conv."
        if p + "batch_norm.weight" in out:
            continue  # a real BatchNorm survived export: keep it
        assert p + "depthwise_conv.weight" in out, f"layer {i}: depthwise conv not found"
        out[p + "batch_norm.weight"] = np.ones(d_model, np.float32)
        out[p + "batch_norm.bias"] = np.zeros(d_model, np.float32)
        out[p + "batch_norm.running_mean"] = np.zeros(d_model, np.float32)
        out[p + "batch_norm.running_var"] = np.full(d_model, 1.0 - BN_EPS, np.float32)
    return out, n_layers, d_model


def lstm_to_torch(W, R, B, hidden):
    """ONNX LSTM gate order i,o,f,c -> PyTorch i,f,g,o."""
    order = [0, 2, 3, 1]
    blk = lambda a: np.concatenate([a[g * hidden:(g + 1) * hidden] for g in order], axis=0)
    return blk(W[0]), blk(R[0]), blk(B[0][:4 * hidden]), blk(B[0][4 * hidden:])


def decoder_tensors(assets, langs):
    out = {}
    dec = load_onnx(assets, "rnnt_decoder")
    inits = initializers(dec)
    out["decoder.prediction.embed.weight"] = inits["prediction.embed.weight"]
    layers = [n for n in dec.graph.node if n.op_type == "LSTM"]
    hidden = int(next(a.i for a in layers[0].attribute if a.name == "hidden_size"))
    for li, node in enumerate(layers):
        w, r, b = (inits[node.input[k]] for k in (1, 2, 3))
        wi, wh, bi, bh = lstm_to_torch(w, r, b, hidden)
        s = f"decoder.prediction.dec_rnn.lstm.%s_l{li}"
        out[s % "weight_ih"], out[s % "weight_hh"] = wi, wh
        out[s % "bias_ih"], out[s % "bias_hh"] = bi, bh

    def linear(name):
        ini = initializers(load_onnx(assets, name))
        w = next(v for k, v in ini.items() if k.startswith("onnx::MatMul"))
        return w.T, ini["bias"]

    out["joint.enc.weight"], out["joint.enc.bias"] = linear("joint_enc")
    out["joint.pred.weight"], out["joint.pred.bias"] = linear("joint_pred")
    pre = load_onnx(assets, "joint_pre_net")
    ops = [n.op_type for n in pre.graph.node]
    assert ops == ["Relu"], f"joint_pre_net is {ops}, expected a single Relu"
    for lang in langs:
        out[f"joint.joint_net.2.{lang}.weight"], out[f"joint.joint_net.2.{lang}.bias"] = \
            linear(f"joint_post_net_{lang}")

    ctc = load_onnx(assets, "ctc_decoder")
    ini = initializers(ctc)
    conv = next(n for n in ctc.graph.node if n.op_type == "Conv")
    out["ctc_decoder.decoder_layers.0.weight"] = ini[conv.input[1]]
    out["ctc_decoder.decoder_layers.0.bias"] = ini[conv.input[2]]
    return out, hidden, layers


def preprocessor(assets):
    ts = torch.jit.load(os.path.join(assets, "preprocessor.ts"), map_location="cpu")
    code, consts = ts.code_with_constants
    c = consts.const_mapping
    # Guard the assumptions the KV values below encode.
    for frag in ('torch.pad(input0, [256, 256], "reflect")',
                 "torch.add(_0, CONSTANTS.c1)",  # lengths = floor(len / hop) + 1
                 "torch.stft(input2, 512, 160, 400",
                 "torch.pow(torch.abs(spec_f0), 2.)", "torch.log(features0)"):
        assert frag in code, f"preprocessor.ts changed: '{frag}' not found"
    window = c["c3"].float().numpy()
    fb = c["c4"].float().numpy().T[None]  # [257, 80] -> NeMo [1, n_mels, n_bins]
    return dict(preemph=float(c["c2"]), log_zero_guard=float(c["c5"]), hop=int(c["c0"]),
                window=window, fb=fb)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--assets", required=True, help="the model's assets/ folder")
    ap.add_argument("--output", required=True)
    ap.add_argument("--dtype", default="f32", choices=["f32", "f16", "q8_0"])
    ap.add_argument("--default-lang", default="",
                    help="language used when none is given (default: none, a language is required)")
    ap.add_argument("--name", default="ai4bharat/indic-conformer-600m-multilingual")
    args = ap.parse_args()
    assets = os.path.realpath(args.assets)

    vocab = json.load(open(os.path.join(assets, "vocab.json"), encoding="utf-8"))
    masks = json.load(open(os.path.join(assets, "language_masks.json"), encoding="utf-8"))
    langs = sorted(vocab)
    if args.default_lang and args.default_lang not in langs:
        sys.exit(f"--default-lang {args.default_lang!r} is not one of {langs}")

    # Global pieces from the per-language views; every language owns a disjoint
    # block of 256 ids plus the shared blank (the last CTC output).
    n_global = len(next(iter(masks.values())))
    blank_global = n_global - 1
    pieces = [None] * blank_global
    token_ids = []
    lang_vocab = None
    for lang in langs:
        ids = np.nonzero(np.asarray(masks[lang], dtype=bool))[0].tolist()
        assert ids[-1] == blank_global, f"{lang}: blank is not the last masked id"
        lv = len(ids) - 1
        assert lang_vocab in (None, lv), "languages have different vocab sizes"
        lang_vocab = lv
        assert len(vocab[lang]) == lv + 1, f"{lang}: vocab.json size {len(vocab[lang])} != {lv + 1}"
        for local, g in enumerate(ids[:-1]):
            assert pieces[g] is None, f"global id {g} owned by two languages"
            pieces[g] = vocab[lang][local]
        token_ids.extend(ids)
    assert all(p is not None for p in pieces), "some global ids belong to no language"

    pp = preprocessor(assets)
    enc, n_layers, d_model = encoder_tensors(assets)
    dec, pred_hidden, lstm_layers = decoder_tensors(assets, langs)
    assert dec["decoder.prediction.embed.weight"].shape[0] == n_global
    assert dec["ctc_decoder.decoder_layers.0.weight"].shape[0] == n_global
    for lang in langs:
        assert dec[f"joint.joint_net.2.{lang}.weight"].shape[0] == lang_vocab + 1
    n_heads = enc["encoder.layers.0.self_attn.pos_bias_u"].shape[0]
    ff_dim = enc["encoder.layers.0.feed_forward1.linear1.weight"].shape[0]
    conv_kernel = enc["encoder.layers.0.conv.depthwise_conv.weight"].shape[-1]
    sub_ch = enc["encoder.pre_encode.conv.0.weight"].shape[0]
    n_sub_convs = len([k for k in enc if re.match(r"encoder\.pre_encode\.conv\.\d+\.weight$", k)])
    sub_factor = 2 ** ((n_sub_convs + 1) // 2)  # dw_striding: conv + (dw, pw) per extra stage
    n_mels = pp["fb"].shape[1]

    w = gguf.GGUFWriter(args.output, "parakeet")
    w.add_string("general.name", args.name)
    w.add_string("parakeet.arch", "hybrid_rnnt_ctc")
    w.add_uint32("parakeet.encoder.feat_in", n_mels)
    w.add_uint32("parakeet.encoder.d_model", d_model)
    w.add_uint32("parakeet.encoder.n_layers", n_layers)
    w.add_uint32("parakeet.encoder.n_heads", n_heads)
    w.add_uint32("parakeet.encoder.ff_dim", ff_dim)
    w.add_uint32("parakeet.encoder.conv_kernel", conv_kernel)
    w.add_string("parakeet.encoder.conv_norm_type", "batch_norm")
    w.add_uint32("parakeet.encoder.subsampling_factor", sub_factor)
    w.add_uint32("parakeet.encoder.subsampling_conv_channels", sub_ch)
    w.add_bool("parakeet.encoder.xscaling", True)  # the graph scales by sqrt(d_model)
    w.add_uint32("parakeet.encoder.pos_emb_max_len", 5000)
    w.add_uint32("parakeet.preprocessor.sample_rate", 16000)
    w.add_uint32("parakeet.preprocessor.n_mels", n_mels)
    w.add_uint32("parakeet.preprocessor.n_fft", 512)
    w.add_uint32("parakeet.preprocessor.win_length", len(pp["window"]))
    w.add_uint32("parakeet.preprocessor.hop_length", pp["hop"])
    w.add_float32("parakeet.preprocessor.preemph", pp["preemph"])
    w.add_float32("parakeet.preprocessor.mag_power", 2.0)
    w.add_string("parakeet.preprocessor.normalize", "per_feature")
    w.add_float32("parakeet.preprocessor.log_zero_guard", pp["log_zero_guard"])
    w.add_string("parakeet.preprocessor.pad_mode", "reflect")
    w.add_bool("parakeet.preprocessor.seq_len_plus_one", True)  # lengths = floor(S/hop) + 1
    # Per-language decoding space: vocab 256, blank 256.
    w.add_uint32("parakeet.vocab_size", lang_vocab)
    w.add_uint32("parakeet.blank_id", lang_vocab)
    w.add_array("parakeet.tokenizer.pieces", pieces)
    w.add_uint32("parakeet.decoder.pred_hidden", pred_hidden)
    w.add_uint32("parakeet.decoder.pred_rnn_layers", len(lstm_layers))
    w.add_int32("parakeet.decoder.sos_id", SOS_ID)
    w.add_uint32("parakeet.joint.joint_hidden", dec["joint.enc.weight"].shape[0])
    w.add_string("parakeet.joint.activation", "relu")
    w.add_uint32("parakeet.decoding.max_symbols", 10)
    w.add_bool("parakeet.multilang.present", True)
    w.add_array("parakeet.multilang.languages", langs)
    w.add_array("parakeet.multilang.token_ids", [int(i) for i in token_ids])
    w.add_string("parakeet.multilang.default_lang", args.default_lang)

    written = quantized = 0
    fb = np.ascontiguousarray(pp["fb"], np.float32)
    tensors = {"preprocessor.featurizer.fb": fb,
               "preprocessor.featurizer.window": np.ascontiguousarray(pp["window"], np.float32)}
    tensors.update(enc)
    tensors.update(dec)
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        qtype = should_quantize(name, list(arr.shape[::-1]), args.dtype)
        if qtype is None:
            w.add_tensor(name, arr)
        else:
            raw = gguf.quantize(arr, qtype)
            w.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=qtype)
            quantized += 1
        written += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.output}: languages={len(langs)} vocab/lang={lang_vocab} layers={n_layers} "
          f"d_model={d_model} tensors={written} dtype={args.dtype} quantized={quantized}")


if __name__ == "__main__":
    main()
