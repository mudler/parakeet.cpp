#!/usr/bin/env python3
"""Reference transcriber for ai4bharat/indic-conformer-600m-multilingual.

Runs the released assets (TorchScript preprocessor + ONNX encoder/decoders) the
same way the HF `model_onnx.py` wrapper does, on CPU, and writes one JSON line
per file with the CTC and RNN-T transcripts and token ids (language-local ids,
the ids parakeet.cpp reports). This is the ground truth parakeet.cpp is
compared against (docs/indicconformer.md).

Needs torch, onnxruntime, numpy and soundfile. Input: 16 kHz mono WAV.

    python scripts/indicconformer_reference.py --assets <hf repo>/assets \
        --lang ta --tsv /tmp/indic_ref.tsv clip1.wav clip2.wav > /tmp/indic_ref.jsonl

  --tsv FILE         also write the manifest test_transcribe_indicconformer
                     reads (PARAKEET_TEST_INDIC_REF): one row per clip,
                     wav<TAB>lang<TAB>rnnt ids<TAB>ctc ids (ids space-separated)

  --sos-mode hf      (default) the HF wrapper: SOS = embedding row 256 and the
                     per-language token ids 0..255 feed the shared embedding.
  --sos-mode nemo    NeMo convention: SOS = zero vector (blank row 5632) and
                     emitted ids are mapped to their global id before the
                     embedding lookup. Used only to decide which semantics the
                     network was trained with.
  --dump DIR         also save mel / encoder output / CTC logits as .npy
"""
import argparse, json, pathlib, sys
import numpy as np, soundfile as sf, torch, onnxruntime as ort

BLANK = 256
MAX_SYMBOLS = 10


class Ref:
    def __init__(self, assets, threads=8):
        assets = pathlib.Path(assets).resolve()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        s = lambda n: ort.InferenceSession(str(assets / f"{n}.onnx"), so, providers=["CPUExecutionProvider"])
        self.pre = torch.jit.load(str(assets / "preprocessor.ts"), map_location="cpu").eval()
        self.enc, self.ctc, self.dec = s("encoder"), s("ctc_decoder"), s("rnnt_decoder")
        self.jenc, self.jpred, self.jpre = s("joint_enc"), s("joint_pred"), s("joint_pre_net")
        self.post = {}
        self._s = s
        self.vocab = json.loads((assets / "vocab.json").read_text(encoding="utf-8"))
        self.masks = json.loads((assets / "language_masks.json").read_text(encoding="utf-8"))

    def encode(self, wav):
        x = torch.from_numpy(wav)[None]
        with torch.inference_mode():
            mel, ml = self.pre(input_signal=x, length=torch.tensor([x.shape[-1]]))
        enc, el = self.enc.run(["outputs", "encoded_lengths"],
                               {"audio_signal": mel.numpy(), "length": ml.numpy()})
        return mel.numpy(), enc, int(el[0])

    def detok(self, ids, lang):
        return "".join(self.vocab[lang][i] for i in ids).replace("▁", " ").strip()

    def ctc_decode(self, enc, lang):
        logits = self.ctc.run(["logprobs"], {"encoder_output": enc})[0][0]  # [T, 5633] raw
        sub = logits[:, self.masks[lang]]
        best = sub.argmax(-1)
        ids = [int(k) for j, k in enumerate(best) if k != BLANK and (j == 0 or k != best[j - 1])]
        return ids, logits

    def rnnt_decode(self, enc, T, lang, sos_mode):
        if lang not in self.post:
            self.post[lang] = self._s(f"joint_post_net_{lang}")
        post = self.post[lang]
        gidx = np.nonzero(np.array(self.masks[lang]))[0]  # local -> global id
        f_all = self.jenc.run(["output"], {"input": enc.transpose(0, 2, 1)})[0]
        h = c = np.zeros((2, 1, 640), np.float32)
        state = (h, c)
        hyp = []
        cache = None
        for t in range(min(T, f_all.shape[1])):
            f = f_all[:, t:t + 1, :]
            for _ in range(MAX_SYMBOLS):
                if cache is None:
                    if sos_mode == "hf":
                        last = hyp[-1] if hyp else 256
                    else:
                        last = int(gidx[hyp[-1]]) if hyp else 5632
                    g, _, s0, s1 = self.dec.run(
                        ["outputs", "prednet_lengths", "states", "162"],
                        {"targets": np.array([[last]], np.int32), "target_length": np.array([1], np.int32),
                         "states.1": state[0], "onnx::Slice_3": state[1]})
                    cache = (self.jpred.run(["output"], {"input": g.transpose(0, 2, 1)})[0], (s0, s1))
                z = self.jpre.run(["output"], {"input": f + cache[0]})[0]
                k = int(post.run(["output"], {"input": z})[0].reshape(-1).argmax())
                if k == BLANK:
                    break
                hyp.append(k)
                state = cache[1]
                cache = None
        return hyp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--lang", default="ta")
    ap.add_argument("--sos-mode", default="hf", choices=["hf", "nemo"])
    ap.add_argument("--dump")
    ap.add_argument("--tsv")
    ap.add_argument("wavs", nargs="+")
    a = ap.parse_args()
    r = Ref(a.assets)
    tsv = open(a.tsv, "w", encoding="utf-8") if a.tsv else None
    for w in a.wavs:
        wav, sr = sf.read(w, dtype="float32")
        assert sr == 16000 and wav.ndim == 1, w
        mel, enc, T = r.encode(wav)
        ctc_ids, ctc_logits = r.ctc_decode(enc, a.lang)
        rnnt_ids = r.rnnt_decode(enc, T, a.lang, a.sos_mode)
        if a.dump:
            d = pathlib.Path(a.dump); d.mkdir(parents=True, exist_ok=True)
            stem = pathlib.Path(w).stem
            np.save(d / f"{stem}.mel.npy", mel[0]); np.save(d / f"{stem}.enc.npy", enc[0])
            np.save(d / f"{stem}.ctc_logits.npy", ctc_logits)
        if tsv:
            tsv.write("\t".join([str(pathlib.Path(w).resolve()), a.lang, " ".join(map(str, rnnt_ids)),
                                 " ".join(map(str, ctc_ids))]) + "\n")
        print(json.dumps({"file": pathlib.Path(w).name, "lang": a.lang, "T": T,
                          "ctc": r.detok(ctc_ids, a.lang), "rnnt": r.detok(rnnt_ids, a.lang),
                          "ctc_ids": ctc_ids, "rnnt_ids": rnnt_ids}, ensure_ascii=False), flush=True)
    if tsv:
        tsv.close()


if __name__ == "__main__":
    sys.exit(main())
