// End-to-end parity for AI4Bharat IndicConformer (multi-softmax multilingual
// hybrid RNN-T/CTC, docs/indicconformer.md) against the ONNX reference.
//
// Checks, for every clip of the reference manifest:
//   * RNN-T and CTC token ids (language-local) == the reference, single clip;
//   * the batched timestamp path gives the same ids as the single-clip path;
// and once per model:
//   * the CTC log-prob matrix has the language's vocab + 1 columns;
//   * an unknown language throws, and with no default language an empty one too;
//   * the C-API path_json_lang returns a document, and stream_begin refuses the
//     model (it is offline only) instead of crashing.
//
// Env (skips with 77 when either is unset):
//   PARAKEET_TEST_GGUF_INDIC   converted GGUF (scripts/convert_indicconformer_to_gguf.py)
//   PARAKEET_TEST_INDIC_REF    manifest from scripts/indicconformer_reference.py --tsv:
//                              wav<TAB>lang<TAB>rnnt ids<TAB>ctc ids
//   PARAKEET_TEST_INDIC_TOL    optional: token edit distance allowed per decode
//                              (default 0; F32 and F16 are exact; Q8_0 drifts by up to ~4)
//
// LABEL model
#include "model.hpp"
#include "audio_io.hpp"
#include "parakeet_capi.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Row {
    std::string wav, lang;
    std::vector<int32_t> rnnt, ctc;
};

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> v;
    std::istringstream is(s);
    int32_t x;
    while (is >> x) v.push_back(x);
    return v;
}

std::vector<Row> read_manifest(const std::string& path) {
    std::vector<Row> rows;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<std::string> col;
        std::string cur;
        for (char c : line) {
            if (c == '\t') { col.push_back(cur); cur.clear(); } else cur += c;
        }
        col.push_back(cur);
        if (col.size() < 4) throw std::runtime_error("bad manifest line: " + line);
        rows.push_back({col[0], col[1], parse_ids(col[2]), parse_ids(col[3])});
    }
    return rows;
}

std::vector<int32_t> ids_of(const pk::Transcription& t) {
    std::vector<int32_t> v;
    for (const pk::TokenInfo& ti : t.tokens) v.push_back(ti.id);
    return v;
}

size_t edit_distance(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<size_t> d(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) d[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        size_t prev = d[0];
        d[0] = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            const size_t cur = d[j];
            d[j] = std::min({d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1] ? 1u : 0u)});
            prev = cur;
        }
    }
    return d[b.size()];
}

int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL: " __VA_ARGS__); std::fprintf(stderr, "\n"); ++g_fail; } } while (0)

bool throws(const std::function<void()>& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

}  // namespace

int main() {
    const char* gguf = std::getenv("PARAKEET_TEST_GGUF_INDIC");
    const char* ref = std::getenv("PARAKEET_TEST_INDIC_REF");
    if (!gguf || !*gguf || !ref || !*ref) {
        std::printf("SKIP: set PARAKEET_TEST_GGUF_INDIC and PARAKEET_TEST_INDIC_REF\n");
        return 77;
    }
    const char* tol_env = std::getenv("PARAKEET_TEST_INDIC_TOL");
    const size_t tol = tol_env ? (size_t)std::strtoul(tol_env, nullptr, 10) : 0;

    std::vector<Row> rows = read_manifest(ref);
    if (rows.empty()) { std::fprintf(stderr, "empty manifest %s\n", ref); return 1; }
    std::unique_ptr<pk::Model> m = pk::Model::load(gguf);
    if (!m) { std::fprintf(stderr, "failed to load %s\n", gguf); return 1; }
    const pk::MultiLangCfg& ml = m->config().multilang;
    if (!ml.present) { std::fprintf(stderr, "%s is not a multilingual multi-softmax model\n", gguf); return 1; }

    // 1. Per clip, single-clip path, both heads.
    std::map<std::string, std::vector<size_t>> by_lang;
    std::vector<std::vector<float>> pcm(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        pk::Audio a;
        if (!pk::load_audio_16k_mono(r.wav, a)) { std::fprintf(stderr, "cannot read %s\n", r.wav.c_str()); return 1; }
        pcm[i] = a.samples;
        by_lang[r.lang].push_back(i);
        const pk::Transcription tr = m->transcribe_with_timestamps(a.samples, 16000, pk::Decoder::kTDT, r.lang);
        const pk::Transcription tc = m->transcribe_with_timestamps(a.samples, 16000, pk::Decoder::kCTC, r.lang);
        const size_t dr = edit_distance(ids_of(tr), r.rnnt), dc = edit_distance(ids_of(tc), r.ctc);
        CHECK(dr <= tol, "%s [%s] rnnt ids differ from the reference (distance %zu)", r.wav.c_str(), r.lang.c_str(), dr);
        CHECK(dc <= tol, "%s [%s] ctc ids differ from the reference (distance %zu)", r.wav.c_str(), r.lang.c_str(), dc);
        CHECK(m->transcribe_pcm(a.samples, 16000, pk::Decoder::kTDT, r.lang) == tr.text,
              "%s: text path != timestamp path", r.wav.c_str());
        std::printf("%s [%s]: rnnt %zu tokens (d=%zu), ctc %zu tokens (d=%zu)\n", r.wav.c_str(), r.lang.c_str(),
                    tr.tokens.size(), dr, tc.tokens.size(), dc);
    }

    // 2. Batched path == single-clip path, per language.
    for (const auto& kv : by_lang) {
        std::vector<std::vector<float>> batch;
        for (size_t i : kv.second) batch.push_back(pcm[i]);
        const std::vector<pk::Transcription> bt =
            m->transcribe_pcm_batch_with_timestamps(batch, 16000, pk::Decoder::kTDT, kv.first);
        for (size_t k = 0; k < kv.second.size(); ++k) {
            const size_t d = edit_distance(ids_of(bt[k]), rows[kv.second[k]].rnnt);
            CHECK(d <= tol, "%s: batched rnnt ids differ (distance %zu)", rows[kv.second[k]].wav.c_str(), d);
        }
    }

    // 3. CTC log-probs are over the language's own classes.
    {
        std::vector<float> logits;
        int T = 0, V = 0;
        m->transcribe_pcm_ctc_logits(pcm[0], 16000, logits, T, V, rows[0].lang);
        CHECK(V == (int)ml.vocab + 1 && T > 0 && logits.size() == (size_t)T * V,
              "ctc logits: V=%d (want %u), T=%d", V, ml.vocab + 1, T);
    }

    // 4. Language errors.
    CHECK(throws([&] { m->transcribe_pcm(pcm[0], 16000, pk::Decoder::kTDT, "xx"); }), "unknown language accepted");
    if (ml.default_lang.empty())
        CHECK(throws([&] { m->transcribe_pcm(pcm[0], 16000, pk::Decoder::kTDT, ""); }),
              "missing language accepted by a model without a default");

    // 5. C-API: JSON with a language; streaming refused cleanly.
    {
        parakeet_ctx* ctx = parakeet_capi_load(gguf);
        CHECK(ctx != nullptr, "parakeet_capi_load failed");
        if (ctx) {
            char* j = parakeet_capi_transcribe_path_json_lang(ctx, rows[0].wav.c_str(), 0, rows[0].lang.c_str());
            CHECK(j && std::string(j).find("\"text\"") != std::string::npos, "path_json_lang: %s",
                  j ? j : parakeet_capi_last_error(ctx));
            if (j) parakeet_capi_free_string(j);
            char* none = parakeet_capi_transcribe_path_json_lang(ctx, rows[0].wav.c_str(), 0, "xx");
            CHECK(none == nullptr, "path_json_lang accepted an unknown language");
            if (none) parakeet_capi_free_string(none);
            parakeet_stream* s = parakeet_capi_stream_begin(ctx);
            CHECK(s == nullptr, "stream_begin accepted an offline multilingual model");
            if (s) parakeet_capi_stream_free(s);
            parakeet_capi_free(ctx);
        }
    }

    if (g_fail) { std::fprintf(stderr, "test_transcribe_indicconformer: %d failure(s)\n", g_fail); return 1; }
    std::printf("test_transcribe_indicconformer: OK (%zu clips, tolerance %zu)\n", rows.size(), tol);
    return 0;
}
