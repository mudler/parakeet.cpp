function(pk_add_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE parakeet)
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

pk_add_test(test_smoke)
pk_add_test(test_run_graph_threads)
pk_add_test(test_nbest_json)
pk_add_test(test_tdt_beam_core)
pk_add_test(test_backend_device)
pk_add_test(test_backend_pool)
pk_add_test(test_audio_io)
pk_add_test(test_model_loader)
pk_add_test(test_model_loader_ternary)
pk_add_test(test_ternary_load_negative)
pk_add_test(test_vad_head)
pk_add_test(test_vad_segmenter)
pk_add_test(test_vad_run_gate)
pk_add_test(test_word_filter)
pk_add_test(test_emission_times)
# C caller with the ABI v11 scene options layout (no model).
add_executable(test_capi_scene_opts_abi test_capi_scene_opts_abi.c)
target_link_libraries(test_capi_scene_opts_abi PRIVATE parakeet)
set_target_properties(test_capi_scene_opts_abi PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_capi_scene_opts_abi COMMAND test_capi_scene_opts_abi)
pk_add_test(test_fft)
pk_add_test(test_mel)
pk_add_test(test_mel_gpu)
pk_add_test(test_subsampling)
pk_add_test(test_subsampling_tiling)
pk_add_test(test_subsampling_batch)
pk_add_test(test_subsampling_batch_causal)
pk_add_test(test_relpos_attention)
pk_add_test(test_relpos_attention_local)
pk_add_test(test_relpos_attention_local_chunked)
pk_add_test(test_relpos_attention_local_memory)
pk_add_test(test_relpos_attention_batch)
pk_add_test(test_conformer)
pk_add_test(test_conformer_batch)
pk_add_test(test_conv_eou)
pk_add_test(test_encoder)
pk_add_test(test_encoder_long)
pk_add_test(test_encoder_batch)
pk_add_test(test_encoder_batch_local)
pk_add_test(test_encoder_eou)
pk_add_test(test_streaming_encoder)
pk_add_test(test_ctc)
pk_add_test(test_prediction)
pk_add_test(test_prediction_step)
pk_add_test(test_prediction_step_batch)
pk_add_test(test_joint)
pk_add_test(test_joint_step_batch)
pk_add_test(test_prompt_kernel)
pk_add_test(test_ternary)
pk_add_test(test_ternary_model)
pk_add_test(test_ternary_long)
pk_add_test(test_fivevalue)
pk_add_test(test_fivevalue_model)
pk_add_test(test_fivevalue_gpu)
add_executable(bench_ternary bench_ternary.cpp)
target_link_libraries(bench_ternary PRIVATE parakeet)
target_include_directories(bench_ternary PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)
add_executable(dump_encoder dump_encoder.cpp)
target_link_libraries(dump_encoder PRIVATE parakeet)
target_include_directories(dump_encoder PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)
add_executable(bench_batch_decode bench_batch_decode.cpp)
target_link_libraries(bench_batch_decode PRIVATE parakeet)
target_include_directories(bench_batch_decode PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)
pk_add_test(test_transducer_core)
pk_add_test(test_tdt_greedy)
pk_add_test(test_tdt_beam)
pk_add_test(test_transducer_greedy_batch)
pk_add_test(test_exact_batch)
pk_add_test(test_transducer_greedy_batch_rnnt)
pk_add_test(test_timestamps_tokens)
pk_add_test(test_timestamps)
pk_add_test(test_transcribe_batch_ts)
pk_add_test(test_decoder_reuse)
pk_add_test(test_tokenizer)
pk_add_test(test_special_token_filter)
# Byte-level BPE tokenizer: the synthetic test always runs; the parity test
# needs the real tokenizer.json (PARAKEET_BPE_TOKENIZER_JSON) and skips (77) without it.
pk_add_test(test_bpe_tokenizer)
pk_add_test(test_bpe_tokenizer_real)
pk_add_test(test_stream_special_pieces)
pk_add_test(test_transcribe)
pk_add_test(test_transcribe_speech)
pk_add_test(test_transcribe_tiled)
pk_add_test(test_transcribe_tdt)
pk_add_test(test_transcribe_0_6b)
pk_add_test(test_transcribe_ctc)
pk_add_test(test_transcribe_rnnt)
pk_add_test(test_transcribe_eou)
# AI4Bharat IndicConformer (multi-softmax multilingual, docs/indicconformer.md).
pk_add_test(test_indicconformer_unit)
pk_add_test(test_transcribe_indicconformer)
set_tests_properties(test_transcribe_indicconformer PROPERTIES LABELS "model")
pk_add_test(test_transcribe_nemotron)
pk_add_test(test_unified_offline)
pk_add_test(test_unified_load_negative)
pk_add_test(test_unified_stream)     # buffered streaming vs NeMo (PARAKEET_TEST_BASELINE_UNIFIED_STREAM)
pk_add_test(test_capi_stream_unified) # C-API v11 buffered streams: feed sizes, presets, refusals (PARAKEET_TEST_GGUF_UNIFIED)
pk_add_test(test_unified_synthetic)  # CPU-only, no checkpoint: runs everywhere
pk_add_test(test_buffered_schedule)  # CPU-only: buffered streaming steps vs NeMo loop, feed-size invariance
pk_add_test(test_buffered_session_pure)  # CPU-only: text delta, UTF-8 hold-back, failure latch, window checks
pk_add_test(test_buffered_locale)  # CPU-only: buffered stream JSON numbers independent of LC_NUMERIC (skips without a comma locale)
pk_add_test(test_rc_mask)           # CPU-only: window-relative RC mask vs NeMo fixture
set_tests_properties(test_rc_mask PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
pk_add_test(test_transcribe_vad)
pk_add_test(test_vad_batched)
pk_add_test(test_streaming_decode)
pk_add_test(test_streaming_eou_reset)
pk_add_test(test_streaming_eou_continue)  # speech after a mid-stream <EOU> (PARAKEET_TEST_WAV_EOU_CONTINUE)
pk_add_test(test_streaming_nemotron)
pk_add_test(test_streaming_mel)
pk_add_test(test_streaming_longrun_bounded)
pk_add_test(test_streaming_word_grouping)
pk_add_test(test_capi)
pk_add_test(test_capi_batch)
pk_add_test(test_capi_concurrency)
pk_add_test(test_pool_stress)
pk_add_test(test_pool_shutdown)
pk_add_test(test_capi_stream)
pk_add_test(test_capi_stream_json)
pk_add_test(test_capi_timestamps)
pk_add_test(test_capi_batch_json)
pk_add_test(test_capi_ctc_logits)
pk_add_test(test_capi_vad)
pk_add_test(test_diarization)
pk_add_test(test_speechlm_audio)
pk_add_test(test_capi_speechlm_audio)  # argument checks run everywhere; the model part needs the GGUFs
pk_add_test(test_encoder_gates)  # CPU-only, no checkpoint: runs everywhere
pk_add_test(test_diarization_accuracy)
pk_add_test(test_sas_merge)
pk_add_test(test_asr_committer)
pk_add_test(test_speaker_registry)
pk_add_test(test_speaker_identifier)
pk_add_test(test_write_atomic)
pk_add_test(test_speaker_encoder)
target_compile_definitions(test_speaker_encoder PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_speaker_encoder PROPERTIES LABELS "model")
pk_add_test(test_speaker_identify)
target_compile_definitions(test_speaker_identify PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_speaker_identify PROPERTIES LABELS "model")
pk_add_test(test_capi_speaker)
target_compile_definitions(test_capi_speaker PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_capi_speaker PROPERTIES LABELS "model")
pk_add_test(test_capi_speaker_embed)
target_compile_definitions(test_capi_speaker_embed PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_capi_speaker_embed PROPERTIES LABELS "model")
pk_add_test(test_speaker_fingerprint)
target_compile_definitions(test_speaker_fingerprint PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_speaker_fingerprint PROPERTIES LABELS "model")
if(TARGET parakeet-cli AND PARAKEET_WITH_VOICEDETECT)
  add_test(NAME test_cli_registry COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/test_cli_registry.sh
           $<TARGET_FILE:parakeet-cli> ${CMAKE_SOURCE_DIR}/tests/fixtures/two_speakers.wav)
  set_tests_properties(test_cli_registry PROPERTIES LABELS "model" SKIP_RETURN_CODE 77)
endif()
pk_add_test(test_capi_diarize_named)
target_compile_definitions(test_capi_diarize_named PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_capi_diarize_named PROPERTIES LABELS "model")
pk_add_test(test_capi_speaker_registry)
pk_add_test(test_combined_offline)
pk_add_test(test_streaming_diarization)
pk_add_test(test_sound_stream)
pk_add_test(test_ced_parity)
set_tests_properties(test_ced_parity PROPERTIES LABELS "model")
pk_add_test(test_sound_capi)
target_compile_definitions(test_sound_capi PRIVATE PK_CED_SOURCE_DIR="${CMAKE_SOURCE_DIR}/third_party/ced.cpp")
set_tests_properties(test_sound_capi PROPERTIES LABELS "model")
pk_add_test(test_scene_stream)
target_compile_definitions(test_scene_stream PRIVATE
  PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  PK_CED_SOURCE_DIR="${CMAKE_SOURCE_DIR}/third_party/ced.cpp")
set_tests_properties(test_scene_stream PROPERTIES LABELS "model")
pk_add_test(test_scene_unified)
target_compile_definitions(test_scene_unified PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_scene_unified PROPERTIES LABELS "model")
pk_add_test(test_scene_render)

if(TARGET parakeet-cli)
  add_test(NAME cli_version_long COMMAND $<TARGET_FILE:parakeet-cli> --version)
  add_test(NAME cli_version_short COMMAND $<TARGET_FILE:parakeet-cli> -V)
  set_tests_properties(cli_version_long cli_version_short
                       PROPERTIES PASS_REGULAR_EXPRESSION "parakeet-cli ")
endif()

if(TARGET parakeet-server)
  add_test(NAME server_version_long COMMAND $<TARGET_FILE:parakeet-server> --version)
  add_test(NAME server_version_short COMMAND $<TARGET_FILE:parakeet-server> -V)
  set_tests_properties(server_version_long server_version_short
                       PROPERTIES PASS_REGULAR_EXPRESSION "parakeet-server ")
endif()

# Server example unit tests: compile the example's pure units directly
# (they are not part of libparakeet). No model or network needed.
add_executable(test_server_format test_server_format.cpp
               ${CMAKE_SOURCE_DIR}/examples/server/openai_format.cpp)
target_include_directories(test_server_format PRIVATE
    ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/examples/server
    ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(test_server_format PRIVATE parakeet)
add_test(NAME test_server_format COMMAND test_server_format)
set_tests_properties(test_server_format PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test_server_resolve test_server_resolve.cpp
               ${CMAKE_SOURCE_DIR}/examples/server/model_fetch.cpp)
target_include_directories(test_server_resolve PRIVATE
    ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/examples/server
    ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(test_server_resolve PRIVATE parakeet)
add_test(NAME test_server_resolve COMMAND test_server_resolve
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(test_server_resolve PROPERTIES SKIP_RETURN_CODE 77)

# Opt-in end-to-end test: drives the real parakeet-server binary, downloading
# the model via its alias. Skips (77) unless PARAKEET_SERVER_E2E=1.
if(TARGET parakeet-server)
  add_test(NAME server_e2e
           COMMAND ${CMAKE_SOURCE_DIR}/tests/server_e2e.sh $<TARGET_FILE:parakeet-server>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(server_e2e PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()

set_tests_properties(test_model_loader test_mel test_mel_gpu test_subsampling test_subsampling_batch test_subsampling_batch_causal test_relpos_attention test_relpos_attention_batch test_relpos_attention_local_chunked
                     test_conformer test_conformer_batch test_conv_eou test_encoder test_encoder_batch test_encoder_batch_local test_encoder_eou
                     test_streaming_encoder test_ctc test_prediction
                     test_prediction_step test_prediction_step_batch
                     test_joint test_joint_step_batch test_prompt_kernel test_transducer_core test_tdt_greedy
                     test_tdt_beam
                     test_transducer_greedy_batch test_transducer_greedy_batch_rnnt test_exact_batch
                     test_timestamps_tokens test_timestamps test_transcribe_batch_ts test_tokenizer test_transcribe
                     test_transcribe_speech test_transcribe_tiled test_transcribe_tdt test_transcribe_0_6b
                     test_transcribe_ctc test_transcribe_rnnt test_transcribe_eou test_transcribe_nemotron
                     test_streaming_decode test_streaming_eou_reset test_streaming_eou_continue test_streaming_nemotron test_streaming_mel test_streaming_longrun_bounded test_capi test_capi_batch test_capi_concurrency test_pool_stress test_pool_shutdown test_capi_stream test_capi_stream_json
                     test_capi_timestamps test_capi_batch_json test_capi_ctc_logits
                     test_combined_offline test_streaming_diarization test_diarization_accuracy test_diarization
                     test_speechlm_audio
                     PROPERTIES LABELS "model")
set_tests_properties(test_ternary_model test_ternary_long test_fivevalue_model test_fivevalue_gpu test_decoder_reuse test_transcribe_vad test_vad_batched test_vad_head test_model_loader_ternary
                     test_ternary_load_negative test_capi_vad PROPERTIES LABELS "model")
# Unified (chunked_limited_with_rc) checkpoint: offline parity and loader gate.
set_tests_properties(test_unified_offline test_unified_load_negative test_unified_stream test_capi_stream_unified
                     PROPERTIES LABELS "model" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# These tests read fixtures/baselines via paths relative to the project root.
set_tests_properties(test_mel test_mel_gpu test_subsampling test_subsampling_batch test_subsampling_batch_causal test_relpos_attention test_relpos_attention_batch test_conformer test_conformer_batch
                     test_conv_eou test_encoder test_encoder_batch test_encoder_batch_local test_encoder_eou test_streaming_encoder
                     test_ctc test_prediction test_prediction_step test_prediction_step_batch
                     test_joint test_joint_step_batch test_prompt_kernel
                     test_transducer_core test_tdt_greedy
                     test_tdt_beam
                     test_transducer_greedy_batch test_transducer_greedy_batch_rnnt test_exact_batch
                     test_timestamps_tokens
                     test_timestamps test_transcribe_batch_ts
                     test_tokenizer test_transcribe
                     test_transcribe_speech test_transcribe_tiled test_transcribe_tdt test_transcribe_0_6b
                     test_transcribe_ctc test_transcribe_rnnt test_transcribe_eou test_transcribe_nemotron
                     test_streaming_decode test_streaming_eou_reset test_streaming_eou_continue test_streaming_nemotron test_streaming_mel test_streaming_longrun_bounded test_capi test_capi_batch test_capi_concurrency test_pool_stress test_pool_shutdown test_capi_stream test_capi_stream_json
                     test_capi_timestamps test_capi_batch_json test_capi_ctc_logits
                     test_combined_offline test_streaming_diarization test_diarization_accuracy test_speechlm_audio test_capi_speechlm_audio test_ternary_model test_ternary_long test_fivevalue_model test_fivevalue_gpu test_transcribe_vad test_vad_batched test_decoder_reuse test_capi_vad
                     PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# ctest runs the stress test in its short form (it is heavy on a loaded machine
# and under sanitizers). Run the binary directly, without
# PARAKEET_STRESS_QUICK, for the full matrix.
set_tests_properties(test_pool_stress PROPERTIES ENVIRONMENT "PARAKEET_STRESS_QUICK=1" TIMEOUT 900)

# Python converter check (skips with exit 77 when the venv/model are absent).
find_program(PARAKEET_PY NAMES python3 HINTS ${CMAKE_SOURCE_DIR}/.venv/bin)
if(PARAKEET_PY)
  add_test(NAME check_convert COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_convert.py)
  set_tests_properties(check_convert PROPERTIES SKIP_RETURN_CODE 77 LABELS "model")

  # CPU-only: the unified metadata writer, with no NeMo and no checkpoint (runs in CI).
  add_test(NAME check_unified_kvs COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_unified_kvs.py)

  # CPU-only: the speech LLM audio converter on a tiny synthetic safetensors (skips when gguf is missing).
  add_test(NAME check_speechlm_convert COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_speechlm_convert.py)
  set_tests_properties(check_speechlm_convert PROPERTIES SKIP_RETURN_CODE 77)

  add_test(NAME check_baseline COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_baseline.py)
  set_tests_properties(check_baseline PROPERTIES SKIP_RETURN_CODE 77 LABELS "model")

  add_test(NAME check_hf_convert COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_hf_convert.py)
  set_tests_properties(check_hf_convert PROPERTIES SKIP_RETURN_CODE 77)

  add_test(NAME check_fermion_reader COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_fermion_reader.py)
  set_tests_properties(check_fermion_reader PROPERTIES SKIP_RETURN_CODE 77)

  add_test(NAME check_bundle COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_bundle.py)
  set_tests_properties(check_bundle PROPERTIES SKIP_RETURN_CODE 77)

  # LLM converter on a synthetic checkpoint; also feeds its GGUF files to test_llm_loader.
  add_test(NAME check_llm_convert COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_llm_convert.py)
  set_tests_properties(check_llm_convert PROPERTIES SKIP_RETURN_CODE 77
    ENVIRONMENT "PARAKEET_TEST_LLM_LOADER=$<TARGET_FILE:test_llm_loader>")

  # Licence table of scripts/publish_hf.py (no network, no model needed).
  add_test(NAME check_publish_hf_licences COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_publish_hf_licences.py)
endif()

pk_add_test(test_speaker_profiles)
add_executable(silero_vad_probe silero_vad_probe.cpp)
target_link_libraries(silero_vad_probe PRIVATE parakeet)
target_include_directories(silero_vad_probe PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)
pk_add_test(test_silero_framer)
# Loader of the Nemotron LLM GGUF (synthetic file, no model needed).
pk_add_test(test_llm_loader)
pk_add_test(test_silero_load_negative)
pk_add_test(test_silero_vad)
pk_add_test(test_vad_options)
pk_add_test(test_capi_vad_silero)
pk_add_test(test_transcribe_vad_silero)
pk_add_test(test_vad_only)
pk_add_test(test_vad_trim_filter)
pk_add_test(test_vad_run_gate_model)
target_compile_definitions(test_silero_vad PRIVATE PK_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_silero_vad test_capi_vad_silero test_transcribe_vad_silero PROPERTIES LABELS "model")
set_tests_properties(test_capi_vad_silero test_transcribe_vad_silero PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(test_vad_only PROPERTIES LABELS "model")
set_tests_properties(test_vad_trim_filter PROPERTIES LABELS "model" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(test_vad_run_gate_model PROPERTIES LABELS "model" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

pk_add_test(test_bundle)
pk_add_test(test_bundle_models)
set_tests_properties(test_bundle_models PROPERTIES LABELS "model" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
if(PARAKEET_WITH_CED AND PARAKEET_WITH_VOICEDETECT)
  pk_add_test(test_bundle_full)
  set_tests_properties(test_bundle_full PROPERTIES LABELS "model" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

# Option parsing of the trim and word filter flags: each bad value exits at
# once, before any model is read.
if(TARGET parakeet-cli)
  function(pk_cli_flag_test name pattern)
    add_test(NAME ${name} COMMAND parakeet-cli transcribe --model none.gguf --input none.wav ${ARGN})
    set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${pattern}")
  endfunction()
  pk_cli_flag_test(cli_min_local_conf_range "--min-local-conf must be in" --min-local-conf 1.5)
  pk_cli_flag_test(cli_min_local_conf_nan "--min-local-conf must be in" --min-local-conf abc)
  pk_cli_flag_test(cli_local_radius_zero "--local-radius must be > 0" --local-radius 0)
  pk_cli_flag_test(cli_vad_trim_negative "--vad-trim must be >= 0" --vad-trim -1)
  pk_cli_flag_test(cli_vad_run_gate_negative "--vad-run-gate must be in" --vad-run-gate -0.1)
  pk_cli_flag_test(cli_vad_run_gate_one "--vad-run-gate must be in" --vad-run-gate 1)
  pk_cli_flag_test(cli_vad_run_gate_text "--vad-run-gate must be in" --vad-run-gate abc)
  function(pk_cli_vad_flag_test name pattern)
    add_test(NAME ${name} COMMAND parakeet-cli vad --model none.gguf --input none.wav ${ARGN})
    set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${pattern}")
  endfunction()
  pk_cli_vad_flag_test(cli_vad_cmd_run_gate_negative "--run-gate must be in" --run-gate -1)
  pk_cli_vad_flag_test(cli_vad_cmd_run_gate_one "--run-gate must be in" --run-gate 1.0)
  pk_cli_vad_flag_test(cli_vad_cmd_run_gate_text "--run-gate must be in" --run-gate x)
  pk_cli_flag_test(cli_filter_with_beam "word filter works with greedy decoding only" --min-local-conf 0.5 --beam-size 4)
  pk_cli_flag_test(cli_filter_with_stream "word filter is offline only" --drop-punct-only --stream)
endif()

# Real-tokenizer parity: a setup test converts tokenizer.json to a GGUF in the
# build tree, then the C++ test compares ids with the committed HF fixture.
set_tests_properties(test_bpe_tokenizer_real PROPERTIES
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  ENVIRONMENT "PARAKEET_BPE_GGUF=${CMAKE_BINARY_DIR}/bpe_tokenizer_test.gguf")
if(PARAKEET_PY)
  # Only with Python is there a setup test to require. Without it the test finds no GGUF
  # and skips (77).
  set_tests_properties(test_bpe_tokenizer_real PROPERTIES FIXTURES_REQUIRED bpe_tokenizer_gguf)
  add_test(NAME bpe_tokenizer_make_gguf
           COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/make_bpe_tokenizer_gguf.py
                   ${CMAKE_BINARY_DIR}/bpe_tokenizer_test.gguf)
  set_tests_properties(bpe_tokenizer_make_gguf PROPERTIES SKIP_RETURN_CODE 77
                       FIXTURES_SETUP bpe_tokenizer_gguf)
  add_test(NAME check_bpe_tokenizer COMMAND ${PARAKEET_PY} ${CMAKE_SOURCE_DIR}/tests/python/check_bpe_tokenizer.py)
  set_tests_properties(check_bpe_tokenizer PROPERTIES SKIP_RETURN_CODE 77)
endif()

# CPU-only, no checkpoint: the cached linear_pos projection of the streaming encoder
# equals the per-step computation it replaced, and the cache stays bounded.
pk_add_test(test_streaming_pos_cache)
