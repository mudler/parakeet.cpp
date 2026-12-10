#pragma once
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
struct ggml_tensor;
struct ggml_context;
struct gguf_context;
struct ggml_backend_buffer;
typedef struct ggml_backend_buffer* ggml_backend_buffer_t;
struct ggml_backend;
typedef struct ggml_backend* ggml_backend_t;
namespace pk {
struct KvView;
// Cache-aware streaming params (Phase 5), populated only for streaming models
// (att_context_style != "regular"). Mirrors NeMo CacheAwareStreamingConfig.
// List fields are stored as int32 arrays in the GGUF (e.g. chunk_size=[9,16]).
struct StreamingCfg {
    std::vector<int32_t> chunk_size;              // per-step encoder chunk frames
    std::vector<int32_t> shift_size;              // per-step shift frames
    std::vector<int32_t> pre_encode_cache_size;   // pre-encode cache (mel frames)
    int32_t cache_drop_size=0;
    int32_t last_channel_cache_size=0;            // attention left-context cache
    int32_t valid_out_len=0;                      // valid encoder frames per step
    int32_t drop_extra_pre_encoded=0;
    bool present=false;                           // true only for streaming models
};
// Unified checkpoints (NeMo att_context_style == "chunked_limited_with_rc"), e.g.
// nvidia/nemotron-labs-unified-asr-0.6b. Offline attention is full context, so
// offline needs nothing from this block. The presets are the buffered-streaming
// windows (80 ms encoder frames) for a later streaming stage. streaming.present
// stays false for these models, so the stream_* C-API refuses them.
struct UnifiedCfg {
    bool present = false;
    std::string conv_context_style = "regular";  // informational (NeMo DCC is not applied at inference)
    std::vector<int32_t> presets;                // flattened [L,C,R] triples, frames
    uint32_t default_preset = 0;                 // index of the default [L,C,R] triple
    // true: the offline encoder gets only floor(samples/hop) mel frames, the count
    // NeMo passes as `length`. Absent (false) for every other GGUF.
    bool valid_length = false;
    uint32_t num_presets() const { return (uint32_t)(presets.size() / 3); }
};
// Prompt-conditioning config (multilingual nemotron). present=false for all
// existing models, which then skip the prompt stage entirely.
struct PromptCfg {
    bool present = false;
    uint32_t num_prompts = 0;
    std::string default_lang;                       // e.g. "auto"
    std::vector<std::string> dict_keys;             // locale strings
    std::vector<int32_t>     dict_vals;             // parallel prompt indices
    // Resolve a locale to its prompt index; -1 if unknown.
    int lang_to_index(const std::string& lang) const {
        for (size_t i = 0; i < dict_keys.size(); ++i)
            if (dict_keys[i] == lang) return (int)dict_vals[i];
        return -1;
    }
    // Resolve target_lang to its prompt index, applying the model default for an
    // empty string. THROWS std::runtime_error on an unknown locale. Shared by the
    // offline (Model::resolve_prompt_index) and streaming (StreamingSession ctor)
    // paths so both reject typos identically (matches the C-API contract).
    int resolve_index_or_throw(const std::string& target_lang) const;
};
// Multi-softmax multilingual checkpoints (AI4Bharat IndicConformer). One shared
// encoder, prediction net and global CTC head; one joint output layer per
// language (joint.joint_net.2.<lang>.*). Each language owns `vocab` global
// token ids plus the shared blank, and decoding runs in that language's own
// (vocab + 1)-class space: local id i < vocab is global id token_ids[lang][i],
// local id `vocab` is blank. present=false for every other model.
struct MultiLangCfg {
    bool present = false;
    uint32_t vocab = 0;                              // tokens per language (blank excluded)
    std::string default_lang;                        // "" = a language is required
    std::vector<std::string> languages;              // e.g. "as", "bn", ..., "ta"
    std::vector<std::vector<int32_t>> token_ids;     // [lang][vocab + 1] global ids (last = blank)
    std::vector<std::vector<std::string>> pieces;    // [lang][vocab] pieces, by local id
    int index_of(const std::string& lang) const {
        for (size_t i = 0; i < languages.size(); ++i)
            if (languages[i] == lang) return (int)i;
        return -1;
    }
    // Resolve target_lang ("" -> default_lang) to a language index. THROWS
    // std::runtime_error when it is empty with no default, or unknown (the
    // message lists the valid codes).
    int resolve_index_or_throw(const std::string& target_lang) const;
};
// Packed ternary encoder linears (moondream/parakeet-redux). present=false for
// every other model; the encoder then uses ordinary <name>.weight tensors.
struct TernaryCfg {
    bool present = false;
    uint32_t group_size = 128;   // scales are per (row, 128 columns)
};
// Five-value encoder linears (Phonon-2.5): two ternary planes per linear, see
// ternary.hpp. present=false for every other model.
struct FiveValueCfg {
    bool present = false;
};
// Voice-activity head on the subsampler output (moondream ultra/redux).
struct VadCfg {
    bool present = false;
    uint32_t d_in = 0;           // input channels (subsampler d_model)
    uint32_t hidden = 0;
    uint32_t kernel = 0;
    float frame_sec = 0.08f;     // seconds per head output frame
};
// Audio side of a speech LLM (arch "speechlm_audio", e.g. Nemotron 3.5 Transcribe):
// the ASR transformer encoder runs in chunks, a diarization model supplies
// per-frame speaker activity, the two are fused and an adapter projects the
// result into the LLM embedding space. present=false for every other model.
struct SpeechLmCfg {
    bool present = false;
    uint32_t llm_dim = 0;               // adapter output width (LLM hidden size)
    uint32_t num_speakers = 0;          // speaker slots of the fusion table
    float activity_threshold = 0.5f;    // p(speaker) above this counts as active
    int32_t chunk_len = 500;            // encoder frames per chunk
    int32_t chunk_left_context = 50;    // context frames before a chunk
    int32_t chunk_right_context = 50;   // context frames after a chunk
};
struct ParakeetConfig {
    std::string arch;
    // encoder
    uint32_t feat_in=0, d_model=0, n_layers=0, n_heads=0, ff_dim=0, conv_kernel=0;
    std::string conv_norm_type;
    uint32_t subsampling_factor=0, subsampling_conv_channels=0, pos_emb_max_len=5000;
    bool xscaling=true;
    // cache-aware streaming / causal config (Phase 5; offline-safe defaults)
    int32_t att_context_left=-1, att_context_right=-1; // [-1,-1] = full context
    std::string att_context_style="regular";            // or "chunked_limited"
    bool causal_downsampling=false;                     // causal subsampling pad
    bool conv_causal=false;                             // causal depthwise conv pad
    bool use_bias=true;     // false for nemotron (encoder linears have no bias)
    StreamingCfg streaming;
    UnifiedCfg unified;     // present=false unless att_context_style is chunked_limited_with_rc
    PromptCfg prompt;       // prompt conditioning (present=false for non-prompt)
    MultiLangCfg multilang; // per-language output heads (present=false otherwise)
    TernaryCfg ternary;     // present=false unless parakeet.ternary.present
    FiveValueCfg fivevalue; // present=false unless parakeet.fivevalue.present
    VadCfg vad;             // present=false unless parakeet.vad.present
    // preprocessor
    uint32_t sample_rate=16000, n_mels=0, n_fft=0, win_length=0, hop_length=0;
    float preemph=0.0f, mag_power=2.0f, log_zero_guard=0.0f;
    std::string normalize;
    std::string pad_mode = "constant";   // STFT center padding: "constant" or "reflect"
    bool seq_len_plus_one = false;       // valid mel frames = floor(S/hop) + 1 (older NeMo)
    // transducer (optional)
    uint32_t pred_hidden=0, pred_rnn_layers=0, joint_hidden=0;
    std::string joint_activation;
    std::vector<int32_t> tdt_durations;
    uint32_t max_symbols=10;  // greedy max symbols per frame (NeMo default 10)
    // Embedding row fed at the first prediction step. -1 (default): NeMo's zero
    // vector. IndicConformer feeds row 256 (parakeet.decoder.sos_id).
    int32_t pred_sos_id=-1;
    // vocab
    uint32_t vocab_size=0, blank_id=0;
    std::vector<std::string> tokenizer_pieces;
    // diarization (SortformerEncLabelModel). present=false for ASR models.
    // The diarization head sits after the transformer encoder: encoder_proj
    // → subpixel_upsample → speaker sigmoid head. See docs/diarization-plan.md.
    struct DiarizationCfg {
        bool present=false;
        uint32_t n_speakers=0;       // max speakers (8 for Nemotron-3-Diarization)
        uint32_t tf_d_model=0;       // sortformer hidden dim (192)
        uint32_t upsample_factor=0; // = subsampling_factor (8 → 10ms frames)
        float frame_resolution_sec=0.01f; // output frame duration
        float onset_threshold=0.5f;  // hysteresis onset
        float offset_threshold=0.5f; // hysteresis offset
        bool streaming_mode=true;       // NeMo diarize() default: streaming
        // --- streaming (speaker cache) config, in ENCODER frames (80 ms) ---
        int32_t chunk_len=264;          // encoder frames per chunk
        int32_t spkcache_len=264;       // speaker cache size
        int32_t fifo_len=0;             // FIFO size (0 for Nemotron-3)
        int32_t spkcache_update_period=264; // frames popped FIFO -> cache per update
        int32_t spkcache_sil_frames_per_spk=1; // reserved silence slots per speaker
        float sil_threshold=0.2f;      // silence detection threshold
        float pred_score_threshold=0.25f; // log-score clamp floor
        float scores_boost_latest=0.05f; // boost for latest frames
        float strong_boost_rate=0.75f;  // strong top-K fraction
        float weak_boost_rate=1.5f;     // weak top-K fraction
        float min_pos_scores_rate=0.5f; // min positive scores fraction
        bool use_learnable_sil_emb=false; // silence embedding is a model param
    } diarization;
    // Diarization encoder config (Nemotron-3-Diarization uses a TransformerEncoder
    // with RoPE, not a FastConformer). These are read from parakeet.encoder.* KVs
    // but only meaningful when arch == "diarization".
    std::string self_attention_model; // "rope" for Nemotron-3-Diarization
    bool qkv_bias=false;              // QKV projection bias (false)
    bool pre_block_norm=true;        // embed_norm before blocks (true)
    float rope_base=10000.0f;        // RoPE theta
    float rotary_fraction=1.0f;      // fraction of head_dim rotated
    // Per-head LayerNorm on q and k before RoPE (parakeet.encoder.qk_norm). Off for
    // every existing model.
    bool qk_norm=false;
    // FFN activation of the transformer encoder (parakeet.encoder.activation):
    // "gelu" is ggml's tanh approximation (the existing diarization models),
    // "gelu_erf" the exact erf form.
    std::string activation="gelu";
    SpeechLmCfg speechlm;
};
class ModelLoader {
public:
    ModelLoader() = default;
    ~ModelLoader();
    bool load(const std::string& path);
    // Loads one component of a bundle GGUF (docs/bundle.md). Reads only that
    // component's tensors; the tensors and keys are seen under their original
    // names. load() refuses a bundle with a message that points here.
    bool load_component(const std::string& path, const std::string& component);
    const ParakeetConfig& config() const { return cfg_; }
    const std::vector<std::string>& tokenizer_pieces() const { return cfg_.tokenizer_pieces; }
    ggml_tensor* tensor(const std::string& name) const; // nullptr if absent
    ggml_context* ggml_ctx() const { return ctx_; }
    // True iff any tensor name ends with suffix (a scan of every tensor).
    bool has_tensor_with_suffix(const std::string& suffix) const {
        for(const auto& kv : tensors_){
            const std::string& n = kv.first;
            if(n.size() >= suffix.size() && n.compare(n.size()-suffix.size(), suffix.size(), suffix)==0) return true;
        }
        return false;
    }

    // Give every weight tensor a CPU backend buffer (ONCE), so graphs can
    // reference the loader's tensors DIRECTLY as leaves with zero per-call
    // copying. The GGUF is loaded with no_alloc=false, so all weight data
    // already lives in one contiguous ctx mem_buffer; this wraps that exact
    // memory via ggml_backend_cpu_buffer_from_ptr (no data movement) and points
    // every tensor's ->buffer at it. After this the weights are valid graph
    // leaves on the CPU backend and reshapes/views of them resolve their data
    // at build time. Idempotent; safe to call once at load. The backend must be
    // the same CPU backend the compute path uses. Returns false on failure.
    bool realize_weights(ggml_backend_t backend);
    bool weights_realized() const { return weights_buf_.load(std::memory_order_acquire) != nullptr; }
    // Opaque per-loader slot for the ternary weight cache (see ternary.cpp).
    // Owned here so cached repacked weights die with the loader that owns the
    // tensors they were built from.
    std::shared_ptr<void>& ternary_store() const { return ternary_store_; }
private:
    bool parse_config(const KvView& kv);
    bool parse_multilang(const KvView& kv);
    mutable std::shared_ptr<void> ternary_store_;
    ParakeetConfig cfg_;
    gguf_context* gguf_ = nullptr;
    ggml_context* ctx_ = nullptr;
    // CPU backend: wraps ctx_ mem_buffer (zero-copy). Device backend: owns the
    // device buffer holding the uploaded weights (mirrored into device_ctx_).
    std::atomic<ggml_backend_buffer_t> weights_buf_{nullptr};
    ggml_context* device_ctx_ = nullptr;  // no_alloc mirror ctx for device weights
    std::unordered_map<std::string, ggml_tensor*> tensors_;
};
}
