#pragma once

#include "ggml.h"

#include <string>
#include <set>
#include <vector>

// One row per enumerator, in enumerator order: (id, gguf name) declares LLM_ARCH_<id> or LLM_KV_<id>, where "%s" in
// a key name stands for the architecture name. A tensor row (id, gguf name, op) declares LLM_TENSOR_<id>; its macro
// I, R or O is the layer (input, repeating, output), "%d" in the name is bid, a second one xid, and op COUNT marks
// a tensor without llm_tensor_info.

#define LLM_ARCH_LIST(X) \
X(CLIP, "clip") \
X(LLAMA, "llama") \
X(LLAMA4, "llama4") \
X(DECI, "deci") \
X(FALCON, "falcon") \
X(BAICHUAN, "baichuan") \
X(GROK, "grok") \
X(GPT2, "gpt2") \
X(GPTJ, "gptj") \
X(GPTNEOX, "gptneox") \
X(MPT, "mpt") \
X(STARCODER, "starcoder") \
X(REFACT, "refact") \
X(BERT, "bert") \
X(MODERN_BERT, "modern-bert") \
X(NOMIC_BERT, "nomic-bert") \
X(NOMIC_BERT_MOE, "nomic-bert-moe") \
X(NEO_BERT, "neo-bert") \
X(JINA_BERT_V2, "jina-bert-v2") \
X(JINA_BERT_V3, "jina-bert-v3") \
X(EUROBERT, "eurobert") \
X(BLOOM, "bloom") \
X(STABLELM, "stablelm") \
X(QWEN, "qwen") \
X(QWEN2, "qwen2") \
X(QWEN2MOE, "qwen2moe") \
X(QWEN2VL, "qwen2vl") \
X(SENSENOVA_U1, "sensenova_u1") \
X(QWEN3, "qwen3") \
X(QWEN3MOE, "qwen3moe") \
X(FLINT, "flint") \
X(QWEN3NEXT, "qwen3next") \
X(QWEN3VL, "qwen3vl") \
X(QWEN3VLMOE, "qwen3vlmoe") \
X(QWEN35, "qwen35") \
X(QWEN35MOE, "qwen35moe") \
X(CLEF, "clef") \
X(VLLM_DECISION2, "vllm-decision2") \
X(CLOVER_MOE, "clover_moe") \
X(QWEN4EXP, "qwen4exp") \
X(PHI2, "phi2") \
X(PHI3, "phi3") \
X(PHIMOE, "phimoe") \
X(PLAMO, "plamo") \
X(PLAMO2, "plamo2") \
X(PLAMO3, "plamo3") \
X(CODESHELL, "codeshell") \
X(ORION, "orion") \
X(INTERNLM2, "internlm2") \
X(MINICPM, "minicpm") \
X(MINICPM3, "minicpm3") \
X(GEMMA, "gemma") \
X(GEMMA2, "gemma2") \
X(GEMMA3, "gemma3") \
X(GEMMA3N, "gemma3n") \
X(GEMMA4, "gemma4") \
X(GEMMA4_ASSISTANT, "gemma4-assistant") \
X(GEMMA_EMBEDDING, "gemma-embedding") \
X(GEMMA_EMBEDDING2, "gemma-embedding2") \
X(STARCODER2, "starcoder2") \
X(MAMBA, "mamba") \
X(MAMBA2, "mamba2") \
X(MAPLE, "maple") \
X(JAMBA, "jamba") \
X(FALCON_H1, "falcon-h1") \
X(XVERSE, "xverse") \
X(COMMAND_R, "command-r") \
X(COHERE2, "cohere2") \
X(COHERE2MOE, "cohere2moe") \
X(DBRX, "dbrx") \
X(OLMO, "olmo") \
X(OLMO2, "olmo2") \
X(OLMOE, "olmoe") \
X(MUSE_GLIMMER, "muse-glimmer") \
X(MUSE_SPARK, "muse-spark") \
X(OPENELM, "openelm") \
X(ARCTIC, "arctic") \
X(DEEPSEEK, "deepseek") \
X(DEEPSEEK2, "deepseek2") \
X(DEEPSEEK2OCR, "deepseek2-ocr") \
X(DEEPSEEK32, "deepseek32") \
X(DEEPSEEK4, "deepseek4") \
X(DEEPSEEK41, "deepseek41") \
X(XING4_0, "xing4_0") \
X(CHATGLM, "chatglm") \
X(GLM4, "glm4") \
X(GLM4_MOE, "glm4moe") \
X(GLM_DSA, "glm-dsa") \
X(BITNET, "bitnet") \
X(T5, "t5") \
X(T5ENCODER, "t5encoder") \
X(JAIS, "jais") \
X(JAIS2, "jais2") \
X(NEMOTRON, "nemotron") \
X(NEMOTRON_H, "nemotron_h") \
X(NEMOTRON_H_MOE, "nemotron_h_moe") \
X(METIS16, "metis16") \
X(EXAONE, "exaone") \
X(EXAONE4, "exaone4") \
X(EXAONE_MOE, "exaone-moe") \
X(RWKV6, "rwkv6") \
X(RWKV6QWEN2, "rwkv6qwen2") \
X(RWKV7, "rwkv7") \
X(ARWKV7, "arwkv7") \
X(GRANITE, "granite") \
X(GRANITE_MOE, "granitemoe") \
X(GRANITE_HYBRID, "granitehybrid") \
X(GRANITE_SWITCH, "graniteswitch") \
X(GRANITE_SWA, "granite_swa") \
X(CHAMELEON, "chameleon") \
X(WAVTOKENIZER_DEC, "wavtokenizer-dec") \
X(PLM, "plm") \
X(BAILINGMOE, "bailingmoe") \
X(BAILINGMOE2, "bailingmoe2") \
X(BAILINGMOE3, "bailingmoe3") \
X(DOTS1, "dots1") \
X(DOTS3NOTE, "dots3note") \
X(ARCEE, "arcee") \
X(AFMOE, "afmoe") \
X(LAGUNA, "laguna") \
X(ERNIE4_5, "ernie4_5") \
X(ERNIE4_5_MOE, "ernie4_5-moe") \
X(HUNYUAN_MOE, "hunyuan-moe") \
X(HUNYUAN_DENSE, "hunyuan-dense") \
X(HUNYUAN_VL, "hunyuan_vl") \
X(HY_V3, "hy_v3") \
X(HY_V4, "hy_v4") \
X(HY_V4_FLASH, "hy_v4_flash") \
X(SMOLLM3, "smollm3") \
X(OPENAI_MOE, "gpt-oss") \
X(LFM2, "lfm2") \
X(LFM2MOE, "lfm2moe") \
X(LFM3, "lfm3") \
X(ZAYA1, "zaya1") \
X(DREAM, "dream") \
X(SMALLTHINKER, "smallthinker") \
X(LLADA, "llada") \
X(LLADA_MOE, "llada-moe") \
X(SEED_OSS, "seed_oss") \
X(GROVEMOE, "grovemoe") \
X(APERTUS, "apertus") \
X(MINIMAX_M2, "minimax-m2") \
X(COGVLM, "cogvlm") \
X(RND1, "rnd1") \
X(PANGU_EMBED, "pangu-embedded") \
X(MISTRAL3, "mistral3") \
X(MISTRAL4, "mistral4") \
X(MISTRAL_LARGE4, "mistral-large4") \
X(PADDLEOCR, "paddleocr") \
X(MIMO2, "mimo2") \
X(STEP35, "step35") \
X(SPARK2_5, "spark2_5") \
X(LLAMA_EMBED, "llama-embed") \
X(MAINCODER, "maincoder") \
X(MAION_CODER, "maion-coder") \
X(KIMI_LINEAR, "kimi-linear") \
X(KIMI_K3, "kimi-k3") \
X(KIMI_K31, "kimi-k31") \
X(RAON1_MINI, "raon1") \
X(GLM5_NEXT, "glm5-next") \
X(TALKIE, "talkie") \
X(MELLUM, "mellum") \
X(EAGLE3, "eagle3") \
X(MINIMAX_M3, "minimax-m3") \
X(DFLASH, "dflash") \
X(NANBEIGE, "nanbeige") \
X(QWEN3TTS, "qwen3tts") \
X(POCKETTTS, "pockettts") \
X(MOSHI, "moshi") \
X(ZONOS3, "zonos3") \
X(KOKORO, "kokoro") \
X(TINY_VOCA, "tiny-voca") \
X(MINIMAX_01, "minimax-01") \
X(HRM_TEXT, "hrm_text") \
X(K2_HORIZON, "k2-horizon") \
X(BEAM, "beam") \
X(KOLIBRI1, "kolibri1") \
X(LIMITE, "limite") \
X(RICURSIVE, "ricursive") \
X(INKLING2, "inkling2") \
X(INKLING2_LOOP, "inkling2_loop") \
X(DOMYN_EDGE, "domynedge") \
X(UNKNOWN, "(unknown)")

#define LLM_KV_LIST(X) \
X(GENERAL_TYPE, "general.type") \
X(GENERAL_ARCHITECTURE, "general.architecture") \
X(GENERAL_QUANTIZATION_VERSION, "general.quantization_version") \
X(GENERAL_ALIGNMENT, "general.alignment") \
X(GENERAL_FILE_TYPE, "general.file_type") \
X(GENERAL_SAMPLING_SEQUENCE, "general.sampling.sequence") \
X(GENERAL_SAMPLING_TOP_K, "general.sampling.top_k") \
X(GENERAL_SAMPLING_TOP_P, "general.sampling.top_p") \
X(GENERAL_SAMPLING_MIN_P, "general.sampling.min_p") \
X(GENERAL_SAMPLING_XTC_PROBABILITY, "general.sampling.xtc_probability") \
X(GENERAL_SAMPLING_XTC_THRESHOLD, "general.sampling.xtc_threshold") \
X(GENERAL_SAMPLING_TEMP, "general.sampling.temp") \
X(GENERAL_SAMPLING_PENALTY_LAST_N, "general.sampling.penalty_last_n") \
X(GENERAL_SAMPLING_PENALTY_REPEAT, "general.sampling.penalty_repeat") \
X(GENERAL_SAMPLING_MIROSTAT, "general.sampling.mirostat") \
X(GENERAL_SAMPLING_MIROSTAT_TAU, "general.sampling.mirostat_tau") \
X(GENERAL_SAMPLING_MIROSTAT_ETA, "general.sampling.mirostat_eta") \
X(GENERAL_NAME, "general.name") \
X(GENERAL_AUTHOR, "general.author") \
X(GENERAL_VERSION, "general.version") \
X(GENERAL_URL, "general.url") \
X(GENERAL_DESCRIPTION, "general.description") \
X(GENERAL_LICENSE, "general.license") \
X(GENERAL_SOURCE_URL, "general.source.url") \
X(GENERAL_SOURCE_HF_REPO, "general.source.huggingface.repository") \
X(GENERAL_TENSOR_EXTRA_NAME, "general.tensor_extra.name") \
X(GENERAL_TENSOR_EXTRA_PREC_A4, "general.tensor_extra.prec_a4") \
X(VOCAB_SIZE, "%s.vocab_size") \
X(VOCAB_SIZE_UNPADDED, "%s.vocab_size_unpadded") \
X(CONTEXT_LENGTH, "%s.context_length") \
X(EMBEDDING_LENGTH, "%s.embedding_length") \
X(EMBEDDING_LENGTH_OUT, "%s.embedding_length_out") \
X(EMBEDDING_LENGTH_PER_LAYER, "%s.embedding_length_per_layer_input") \
X(FEATURES_LENGTH, "%s.features_length") \
X(BLOCK_COUNT, "%s.block_count") \
X(LEADING_DENSE_BLOCK_COUNT, "%s.leading_dense_block_count") \
X(ATTN_RES_BLOCK_SIZE, "%s.attn_res.block_size") \
X(ACTIVATION_SITU_BETA, "%s.activation.situ_beta") \
X(ACTIVATION_SITU_LINEAR_BETA, "%s.activation.situ_linear_beta") \
X(FEED_FORWARD_LENGTH, "%s.feed_forward_length") \
X(EXPERT_FEED_FORWARD_LENGTH, "%s.expert_feed_forward_length") \
X(EXPERT_SHARED_FEED_FORWARD_LENGTH, "%s.expert_shared_feed_forward_length") \
X(EXPERT_CHUNK_FEED_FORWARD_LENGTH, "%s.expert_chunk_feed_forward_length") \
X(SWIGLU_CLAMP_EXP, "%s.swiglu_clamp_exp") \
X(SWIGLU_CLAMP_SHEXP, "%s.swiglu_clamp_shexp") \
X(SWIGLU_CLAMP, "%s.swiglu_clamp") \
X(USE_PARALLEL_RESIDUAL, "%s.use_parallel_residual") \
X(TENSOR_DATA_LAYOUT, "%s.tensor_data_layout") \
X(EXPERT_COUNT, "%s.expert_count") \
X(EXPERT_USED_COUNT, "%s.expert_used_count") \
X(EXPERT_SHARED_COUNT, "%s.expert_shared_count") \
X(EXPERT_GROUP_COUNT, "%s.expert_group_count") \
X(EXPERT_GROUP_USED_COUNT, "%s.expert_group_used_count") \
X(EXPERT_WEIGHTS_SCALE, "%s.expert_weights_scale") \
X(EXPERT_WEIGHTS_NORM, "%s.expert_weights_norm") \
X(EXPERT_LATENT_LENGTH, "%s.expert_latent_length") \
X(EXPERT_GATING_FUNC, "%s.expert_gating_func") \
X(EXPERT_GROUP_SCALE, "%s.expert_group_scale") \
X(EXPERTS_PER_GROUP, "%s.experts_per_group") \
X(MOE_EVERY_N_LAYERS, "%s.moe_every_n_layers") \
X(MOE_LATENT_SIZE, "%s.moe_latent_size") \
X(POST_NORM_EPS, "%s.post_norm_epsilon") \
X(NEXTN_PREDICT_LAYERS, "%s.nextn_predict_layers") \
X(NUM_DEEPSTACK_LAYERS, "%s.n_deepstack_layers") \
X(DEEPSTACK_MAPPING, "%s.deepstack_mapping") \
X(HIDDEN_ACT, "%s.hidden_activation") \
X(POOLING_TYPE, "%s.pooling_type") \
X(LOGIT_SCALE, "%s.logit_scale") \
X(DECODER_START_TOKEN_ID, "%s.decoder_start_token_id") \
X(DECODER_BLOCK_COUNT, "%s.decoder_block_count") \
X(ATTN_LOGIT_SOFTCAPPING, "%s.attn_logit_softcapping") \
X(ROUTER_LOGIT_SOFTCAPPING, "%s.router_logit_softcapping") \
X(ROUTER_HIDDEN_SIZE, "%s.router_hidden_size") \
X(FINAL_LOGIT_SOFTCAPPING, "%s.final_logit_softcapping") \
X(FINAL_LOGIT_SIGMOID_CAPPING, "%s.final_logit_sigmoid_capping") \
X(SWIN_NORM, "%s.swin_norm") \
X(RESCALE_EVERY_N_LAYERS, "%s.rescale_every_n_layers") \
X(TIME_MIX_EXTRA_DIM, "%s.time_mix_extra_dim") \
X(TIME_DECAY_EXTRA_DIM, "%s.time_decay_extra_dim") \
X(RESIDUAL_SCALE, "%s.residual_scale") \
X(EMBEDDING_SCALE, "%s.embedding_scale") \
X(ADAPTER_COUNT, "%s.adapters.count") \
X(ADAPTER_TOKEN_IDS_ACTIVATE, "%s.adapters.token_ids_activate") \
X(ADAPTER_TOKEN_IDS_SUBSTITUTE, "%s.adapters.token_ids_substitute") \
X(ADAPTER_LORA_RANK, "%s.adapters.lora_rank") \
X(ADAPTER_ROUTER_GAIN, "%s.adapters.router_gain") \
X(TOKEN_SHIFT_COUNT, "%s.token_shift_count") \
X(INTERLEAVE_MOE_LAYER_STEP, "%s.interleave_moe_layer_step") \
X(FULL_ATTENTION_INTERVAL, "%s.full_attention_interval") \
X(NUM_LOOPS, "%s.num_loops") \
X(SKIP_LOOP_FINAL_NORM, "%s.skip_loop_final_norm") \
X(HRM_LAYERS_PER_STACK, "%s.hrm.layers_per_stack") \
X(HRM_H_CYCLES, "%s.hrm.h_cycles") \
X(HRM_L_CYCLES, "%s.hrm.l_cycles") \
X(HRM_PREFIX_LM, "%s.hrm.prefix_lm") \
X(LOOP_START, "%s.loop.start") \
X(LOOP_END, "%s.loop.end") \
X(LOOP_COUNT, "%s.loop.count") \
X(LOOP_GATE_RANK, "%s.loop.gate_rank") \
X(LOOP_VARYING, "%s.loop.varying") \
X(METIS_PASS_COUNT, "%s.metis.pass_count") \
X(METIS_MEMORY_LENGTH, "%s.metis.memory_length") \
X(METIS_ROUTE_LENGTH, "%s.metis.route_length") \
X(METIS_CONTINUATION_LOGIT_LIMIT, "%s.metis.continuation_logit_limit") \
X(REALTIME_DELAY_TOKENS, "%s.realtime_delay_tokens") \
X(CLASSIFIER_FREE_GUIDANCE, "%s.classifier_free_guidance") \
X(MUDD_FEED_FORWARD_LENGTH, "%s.mudd.feed_forward_length") \
X(MUDD_TAP_COUNT, "%s.mudd.tap_count") \
X(MUDD_TAP_INDICES, "%s.mudd.tap_indices") \
X(ATTENTION_HEAD_COUNT, "%s.attention.head_count") \
X(ATTENTION_HEAD_COUNT_KV, "%s.attention.head_count_kv") \
X(ATTENTION_MAX_ALIBI_BIAS, "%s.attention.max_alibi_bias") \
X(ATTENTION_CLAMP_KQV, "%s.attention.clamp_kqv") \
X(ATTENTION_KEY_LENGTH, "%s.attention.key_length") \
X(ATTENTION_VALUE_LENGTH, "%s.attention.value_length") \
X(ATTENTION_LAYERNORM_EPS, "%s.attention.layer_norm_epsilon") \
X(ATTENTION_LAYERNORM_RMS_EPS, "%s.attention.layer_norm_rms_epsilon") \
X(ATTENTION_LATENT_NORM_RMS_EPS, "%s.attention.latent_norm_rms_epsilon") \
X(ATTENTION_GROUPNORM_EPS, "%s.attention.group_norm_epsilon") \
X(ATTENTION_GROUPNORM_GROUPS, "%s.attention.group_norm_groups") \
X(ATTENTION_CAUSAL, "%s.attention.causal") \
X(ATTENTION_Q_LORA_RANK, "%s.attention.q_lora_rank") \
X(ATTENTION_KV_LORA_RANK, "%s.attention.kv_lora_rank") \
X(ATTENTION_DECAY_LORA_RANK, "%s.attention.decay_lora_rank") \
X(ATTENTION_ICLR_LORA_RANK, "%s.attention.iclr_lora_rank") \
X(ATTENTION_VALUE_RESIDUAL_MIX_LORA_RANK, "%s.attention.value_residual_mix_lora_rank") \
X(ATTENTION_GATE_LORA_RANK, "%s.attention.gate_lora_rank") \
X(ATTENTION_RELATIVE_BUCKETS_COUNT, "%s.attention.relative_buckets_count") \
X(ATTENTION_SLIDING_WINDOW, "%s.attention.sliding_window") \
X(ATTENTION_SLIDING_WINDOW_PATTERN, "%s.attention.sliding_window_pattern") \
X(ATTENTION_SCALE, "%s.attention.scale") \
X(ATTENTION_ROPE_PATTERN, "%s.attention.rope_pattern") \
X(ATTENTION_VALUE_EXPERT_COUNT, "%s.attention.value_expert_count") \
X(ATTENTION_VALUE_EXPERT_USED_COUNT, "%s.attention.value_expert_used_count") \
X(ATTENTION_XSA_EPS, "%s.attention.xsa_epsilon") \
X(ATTENTION_OUTPUT_SCALE, "%s.attention.output_scale") \
X(ATTENTION_VALUE_SCALE, "%s.attention.value_scale") \
X(ATTENTION_TEMPERATURE_LENGTH, "%s.attention.temperature_length") \
X(ATTENTION_TEMPERATURE_SCALE, "%s.attention.temperature_scale") \
X(ATTENTION_KEY_LENGTH_MLA, "%s.attention.key_length_mla") \
X(ATTENTION_VALUE_LENGTH_MLA, "%s.attention.value_length_mla") \
X(ATTENTION_KEY_LENGTH_SWA, "%s.attention.key_length_swa") \
X(ATTENTION_VALUE_LENGTH_SWA, "%s.attention.value_length_swa") \
X(ATTENTION_KEY_LENGTH_MLA_SWA, "%s.attention.key_length_mla_swa") \
X(ATTENTION_VALUE_LENGTH_MLA_SWA, "%s.attention.value_length_mla_swa") \
X(ATTENTION_KV_LORA_RANK_SWA, "%s.attention.kv_lora_rank_swa") \
X(ATTENTION_INDEXER_HEAD_COUNT, "%s.attention.indexer.head_count") \
X(ATTENTION_INDEXER_KEY_LENGTH, "%s.attention.indexer.key_length") \
X(ATTENTION_INDEXER_TOP_K, "%s.attention.indexer.top_k") \
X(ATTENTION_INDEXER_BLOCK_SIZE, "%s.attention.indexer.block_size") \
X(ATTENTION_INDEXER_LOCAL_BLOCKS, "%s.attention.indexer.local_blocks") \
X(ATTENTION_INDEXER_TYPES, "%s.attention.indexer.types") \
X(ATTENTION_INDEXER_KPOOL, "%s.attention.indexer.kpool") \
X(ATTENTION_INDEXER_KPOOL_SELECT_TAIL, "%s.attention.indexer.kpool_select_tail") \
X(ATTENTION_INDEXER_SOURCE_LAYERS, "%s.attention.indexer.source_layers") \
X(ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, "%s.attention.indexer.candidate_source_layer") \
X(ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, "%s.attention.indexer.candidate_top_k_blocks") \
X(ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE, "%s.attention.indexer.candidate_block_size") \
X(ATTENTION_KV_SOURCE_LAYERS, "%s.attention.kv_source_layers") \
X(ATTENTION_OUTPUT_GROUP_COUNT, "%s.attention.output_group_count") \
X(ATTENTION_OUTPUT_LORA_RANK, "%s.attention.output_lora_rank") \
X(ATTENTION_PASS_LORA_RANK, "%s.attention.pass_lora_rank") \
X(ATTENTION_COMPRESS_ROPE_FREQ_BASE, "%s.attention.compress_rope_freq_base") \
X(ATTENTION_COMPRESS_RATIOS, "%s.attention.compress_ratios") \
X(ATTENTION_SHARED_KV_LAYERS, "%s.attention.shared_kv_layers") \
X(ATTENTION_KV_SOURCE_MAP, "%s.attention.kv_source_map") \
X(ATTENTION_RECURRENT_LAYERS, "%s.attention.recurrent_layers") \
X(ATTENTION_RELATIVE_LENGTH, "%s.attention.relative_length") \
X(ATTENTION_RELATIVE_EXTENT, "%s.attention.relative_extent") \
X(ATTENTION_QK_CLIP, "%s.attention.qk_clip") \
X(ATTENTION_RELATIVE_CLIP, "%s.attention.relative_clip") \
X(ATTENTION_LOG_SCALE_FLOOR, "%s.attention.log_scale_floor") \
X(ATTENTION_LOG_SCALE_ALPHA, "%s.attention.log_scale_alpha") \
X(HYPER_CONNECTION_COUNT, "%s.hyper_connection.count") \
X(HYPER_CONNECTION_SINKHORN_ITERATIONS, "%s.hyper_connection.sinkhorn_iterations") \
X(HYPER_CONNECTION_EPSILON, "%s.hyper_connection.epsilon") \
X(HYPER_CONNECTION_MAGNITUDE, "%s.hyper_connection.magnitude") \
X(HYPER_CONNECTION_LOW_RANK, "%s.hyper_connection.low_rank") \
X(HYPER_CONNECTION_SINGLE_PASS, "%s.hyper_connection.single_pass") \
X(ENGRAM_PAD_TOKEN_ID, "%s.engram.pad_token_id") \
X(ENGRAM_TOKEN_MAP, "%s.engram.token_map") \
X(PLE_LAYERS, "%s.ple.layers") \
X(PLE_NGRAM_SIZE, "%s.ple.ngram_size") \
X(PLE_HEADS_PER_NGRAM, "%s.ple.heads_per_ngram") \
X(PLE_CONV_KERNEL, "%s.ple.conv_kernel") \
X(PLE_LAYER_MULTIPLIERS, "%s.ple.layer_multipliers") \
X(PLE_HEAD_OFFSETS, "%s.ple.head_offsets") \
X(PLE_HEAD_VOCAB_SIZES, "%s.ple.head_vocab_sizes") \
X(PLE_EOS_TOKEN_ID, "%s.ple.eos_token_id") \
X(PLE_IMAGE_TOKEN_ID, "%s.ple.image_token_id") \
X(HASH_LAYER_COUNT, "%s.hash_layer_count") \
X(ROPE_DIMENSION_COUNT, "%s.rope.dimension_count") \
X(ROPE_DIMENSION_COUNT_SWA, "%s.rope.dimension_count_swa") \
X(ROPE_DIMENSION_SECTIONS, "%s.rope.dimension_sections") \
X(ROPE_SECTION_ORDER, "%s.rope.section_order") \
X(ROPE_FREQ_BASE, "%s.rope.freq_base") \
X(ROPE_FREQ_BASE_SPATIAL, "%s.rope.freq_base_spatial") \
X(ROPE_FREQ_BASE_SWA, "%s.rope.freq_base_swa") \
X(ROPE_SCALE_LINEAR, "%s.rope.scale_linear") \
X(ROPE_SCALING_TYPE, "%s.rope.scaling.type") \
X(ROPE_SCALING_FACTOR, "%s.rope.scaling.factor") \
X(ROPE_SCALING_ALPHA, "%s.rope.scaling.alpha") \
X(ROPE_SCALING_ATTN_FACTOR, "%s.rope.scaling.attn_factor") \
X(ROPE_SCALING_ORIG_CTX_LEN, "%s.rope.scaling.original_context_length") \
X(ROPE_SCALING_FINETUNED, "%s.rope.scaling.finetuned") \
X(ROPE_SCALING_YARN_LOG_MUL, "%s.rope.scaling.yarn_log_multiplier") \
X(ROPE_SCALING_YARN_EXT_FACTOR, "%s.rope.scaling.yarn_ext_factor") \
X(ROPE_SCALING_YARN_ATTN_FACTOR, "%s.rope.scaling.yarn_attn_factor") \
X(ROPE_SCALING_YARN_BETA_FAST, "%s.rope.scaling.yarn_beta_fast") \
X(ROPE_SCALING_YARN_BETA_SLOW, "%s.rope.scaling.yarn_beta_slow") \
X(SPLIT_NO, "split.no") \
X(SPLIT_COUNT, "split.count") \
X(SPLIT_TENSORS_COUNT, "split.tensors.count") \
X(SSM_INNER_SIZE, "%s.ssm.inner_size") \
X(SSM_CONV_KERNEL, "%s.ssm.conv_kernel") \
X(SSM_STATE_SIZE, "%s.ssm.state_size") \
X(SSM_TIME_STEP_RANK, "%s.ssm.time_step_rank") \
X(SSM_GROUP_COUNT, "%s.ssm.group_count") \
X(SSM_DT_B_C_RMS, "%s.ssm.dt_b_c_rms") \
X(SSM_NORM_EPS, "%s.ssm.norm_epsilon") \
X(KDA_HEAD_DIM, "%s.kda.head_dim") \
X(KDA_SAFE_GATE, "%s.kda.safe_gate") \
X(KDA_GATE_LOWER_BOUND, "%s.kda.gate_lower_bound") \
X(WKV_HEAD_SIZE, "%s.wkv.head_size") \
X(TOKENIZER_MODEL, "tokenizer.ggml.model") \
X(TOKENIZER_PRE, "tokenizer.ggml.pre") \
X(TOKENIZER_LIST, "tokenizer.ggml.tokens") \
X(TOKENIZER_TOKEN_TYPE, "tokenizer.ggml.token_type") \
X(TOKENIZER_TOKEN_TYPE_COUNT, "tokenizer.ggml.token_type_count") \
X(TOKENIZER_SCORES, "tokenizer.ggml.scores") \
X(TOKENIZER_MERGES, "tokenizer.ggml.merges") \
X(TOKENIZER_BOS_ID, "tokenizer.ggml.bos_token_id") \
X(TOKENIZER_EOS_ID, "tokenizer.ggml.eos_token_id") \
X(TOKENIZER_EOT_ID, "tokenizer.ggml.eot_token_id") \
X(TOKENIZER_EOM_ID, "tokenizer.ggml.eom_token_id") \
X(TOKENIZER_UNK_ID, "tokenizer.ggml.unknown_token_id") \
X(TOKENIZER_SEP_ID, "tokenizer.ggml.seperator_token_id") \
X(TOKENIZER_PAD_ID, "tokenizer.ggml.padding_token_id") \
X(TOKENIZER_CLS_ID, "tokenizer.ggml.cls_token_id") \
X(TOKENIZER_MASK_ID, "tokenizer.ggml.mask_token_id") \
X(TOKENIZER_ADD_BOS, "tokenizer.ggml.add_bos_token") \
X(TOKENIZER_ADD_EOS, "tokenizer.ggml.add_eos_token") \
X(TOKENIZER_ADD_SEP, "tokenizer.ggml.add_sep_token") \
X(TOKENIZER_DNA_AUTO_TAGS, "tokenizer.ggml.dna_auto_tags") \
X(TOKENIZER_ADD_PREFIX, "tokenizer.ggml.add_space_prefix") \
X(TOKENIZER_REMOVE_EXTRA_WS, "tokenizer.ggml.remove_extra_whitespaces") \
X(TOKENIZER_CLEAN_SPACES, "tokenizer.ggml.clean_spaces") \
X(TOKENIZER_PRECOMPILED_CHARSMAP, "tokenizer.ggml.precompiled_charsmap") \
X(TOKENIZER_HF_JSON, "tokenizer.huggingface.json") \
X(TOKENIZER_RWKV, "tokenizer.rwkv.world") \
X(TOKENIZER_CHAT_TEMPLATE, "tokenizer.chat_template") \
X(TOKENIZER_NORMALIZER_NFC, "tokenizer.ggml.normalizer.nfc") \
X(TOKENIZER_NORMALIZER_LOWERCASE, "tokenizer.ggml.normalizer.lowercase") \
X(TOKENIZER_NORMALIZER_STRIP_ACCENTS, "tokenizer.ggml.normalizer.strip_accents") \
X(TOKENIZER_METASPACE_PREPEND_SCHEME, "tokenizer.ggml.metaspace.prepend_scheme") \
X(TOKENIZER_FIM_PRE_ID, "tokenizer.ggml.fim_pre_token_id") \
X(TOKENIZER_FIM_SUF_ID, "tokenizer.ggml.fim_suf_token_id") \
X(TOKENIZER_FIM_MID_ID, "tokenizer.ggml.fim_mid_token_id") \
X(TOKENIZER_FIM_PAD_ID, "tokenizer.ggml.fim_pad_token_id") \
X(TOKENIZER_FIM_REP_ID, "tokenizer.ggml.fim_rep_token_id") \
X(TOKENIZER_FIM_SEP_ID, "tokenizer.ggml.fim_sep_token_id") \
X(TOKENIZER_SUPPRESS_TOKENS, "tokenizer.ggml.suppress_tokens") \
X(ADAPTER_TYPE, "adapter.type") \
X(ADAPTER_LORA_ALPHA, "adapter.lora.alpha") \
X(ADAPTER_LORA_TASK_NAME, "adapter.lora.task_name") \
X(ADAPTER_LORA_PROMPT_PREFIX, "adapter.lora.prompt_prefix") \
X(ADAPTER_ALORA_INVOCATION_TOKENS, "adapter.alora.invocation_tokens") \
X(POSNET_EMBEDDING_LENGTH, "%s.posnet.embedding_length") \
X(POSNET_BLOCK_COUNT, "%s.posnet.block_count") \
X(CONVNEXT_EMBEDDING_LENGTH, "%s.convnext.embedding_length") \
X(CONVNEXT_BLOCK_COUNT, "%s.convnext.block_count") \
X(CLASSIFIER_OUTPUT_LABELS, "%s.classifier.output_labels") \
X(CLASSIFIER_POOLING_TYPE, "%s.classifier.pooling_type") \
X(CLASSIFIER_ACTIVATION, "%s.classifier.activation") \
X(DECISION_BLOCK_COUNT, "%s.decision.block_count") \
X(DECISION_ROUTING_BLOCK_COUNT, "%s.decision.routing_block_count") \
X(DECISION_HEAD_COUNT, "%s.decision.head_count") \
X(DECISION_LABELS, "%s.decision.labels") \
X(TARGET_LAYERS, "%s.target_layers") \
X(TARGET_HIDDEN_SIZE, "%s.target_hidden_size") \
X(DFLASH_BLOCK_SIZE, "%s.block_size") \
X(DFLASH_CONV_KERNEL_SIZE, "%s.conv_kernel_size") \
X(DFLASH_CONV_GROUP_SIZE, "%s.conv_group_size") \
X(DFLASH_SELECTOR_RANK, "%s.selector_rank") \
X(DFLASH_SELECTOR_TOP_K, "%s.selector_top_k") \
X(DFLASH_SELECTOR_SOFTCAP_AFTER_CORRECTION, "%s.selector_softcap_after_correction") \
X(DFLASH_HAS_MARKOV_CONTEXT, "%s.has_markov_context") \
X(LILICORR_HIDDEN_SIZE, "lilicorr.hidden_size") \
X(LILICORR_CANDIDATE_TOPK, "lilicorr.candidate_topk") \
X(LILICORR_NUM_HEADS, "lilicorr.num_heads") \
X(LILICORR_NUM_LAYERS, "lilicorr.num_layers") \
X(LILICORR_VECTOR_EPS, "lilicorr.vector_eps") \
X(LILICORR_LOGIT_SCALE, "lilicorr.logit_scale") \
X(LILICORR_FACTOR_DIM, "lilicorr.factor_dim") \
X(LILICORR_MLP_HIDDEN_SIZE, "lilicorr.mlp_hidden_size") \
X(NORM_BEFORE_RESIDUAL, "%s.norm_before_residual") \
X(NORM_BEFORE_FC, "%s.norm_before_fc") \
X(SHORTCONV_L_CACHE, "%s.shortconv.l_cache") \
X(XIELU_ALPHA_N, "xielu.alpha_n") \
X(XIELU_ALPHA_P, "xielu.alpha_p") \
X(XIELU_BETA, "xielu.beta") \
X(XIELU_EPS, "xielu.eps") \
X(PRISM_HADAMARD_VERSION, "prism.hadamard.version") \
X(PRISM_HADAMARD_TIED_OUTPUT, "prism.hadamard.tied_output") \
X(PRISM_HADAMARD_BLOCK_SIZE, "prism.hadamard.block_size") \
X(PRISM_HADAMARD_TRANSFORM, "prism.hadamard.transform") \
X(PRISM_HADAMARD_AXIS, "prism.hadamard.axis") \
X(PRISM_HADAMARD_SIGN_MODE, "prism.hadamard.sign_mode") \
X(PRISM_HADAMARD_SIGN_WIDTHS, "prism.hadamard.sign_widths") \
X(PRISM_HADAMARD_SIGN_VALUES, "prism.hadamard.sign_values") \
X(PRISM_HADAMARD_WEIGHT_NAMES, "prism.hadamard.weight_names") \
X(PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, "prism.hadamard.inverse_weight_names") \
X(PRISM_HADAMARD_GDN_V_GROUPED, "prism.hadamard.gdn_v_grouped") \
X(TOKENIZER_PREFIX_ID, "tokenizer.ggml.prefix_token_id") \
X(TOKENIZER_SUFFIX_ID, "tokenizer.ggml.suffix_token_id") \
X(TOKENIZER_MIDDLE_ID, "tokenizer.ggml.middle_token_id") \
X(DENSE_2_FEAT_IN, "%s.dense_2_feat_in") \
X(DENSE_2_FEAT_OUT, "%s.dense_2_feat_out") \
X(DENSE_3_FEAT_IN, "%s.dense_3_feat_in") \
X(DENSE_3_FEAT_OUT, "%s.dense_3_feat_out")

#define LLM_TENSOR_LIST(I, R, O) \
I(TOKEN_EMBD, "token_embd", GET_ROWS) \
R(TOKEN_EMBD_NORM, "token_embd_norm", MUL) \
R(TOKEN_EMBD_PROJ, "token_embd_proj", MUL_MAT) \
I(TOKEN_TYPES, "token_types", GET_ROWS) \
I(POS_EMBD, "position_embd", GET_ROWS) \
O(DENSE_2_OUT, "dense_2", MUL_MAT) \
O(DENSE_3_OUT, "dense_3", MUL_MAT) \
O(OUTPUT, "output", MUL_MAT) \
O(OUTPUT_NORM, "output_norm", MUL) \
O(OUTPUT_NORM_LFM2, "token_embd_norm", MUL) \
O(OUTPUT_RES_QUERY, "output_res_query", MUL_MAT) \
R(ROPE_FREQS, "rope_freqs", ROPE) \
R(ROPE_FACTORS_LONG, "rope_factors_long", ROPE) \
R(ROPE_FACTORS_SHORT, "rope_factors_short", ROPE) \
R(ATTN_Q, "blk.%d.attn_q", MUL_MAT) \
R(ATTN_K, "blk.%d.attn_k", MUL_MAT) \
R(ATTN_V, "blk.%d.attn_v", MUL_MAT) \
R(ATTN_QKV, "blk.%d.attn_qkv", MUL_MAT) \
R(ATTN_OUT, "blk.%d.attn_output", MUL_MAT) \
R(ATTN_NORM, "blk.%d.attn_norm", MUL) \
R(ATTN_NORM_2, "blk.%d.attn_norm_2", MUL) \
R(ATTN_OUT_NORM, "blk.%d.attn_output_norm", MUL) \
R(ATTN_POST_NORM, "blk.%d.post_attention_norm", MUL) \
R(ATTN_ROT_EMBD, "blk.%d.attn_rot_embd", COUNT) \
R(ATTN_SINKS, "blk.%d.attn_sinks", SCALE) \
R(ATTN_SSMAX, "blk.%d.attn_ssmax", MUL) \
R(ATTN_GATE, "blk.%d.attn_gate", MUL_MAT) \
R(ATTN_RESID_ALPHA, "blk.%d.attn_resid_alpha", MUL) \
R(ATTN_RESID_BETA, "blk.%d.attn_resid_beta", MUL) \
R(ATTN_REL, "blk.%d.attn_rel", MUL_MAT) \
R(ATTN_REL_BIAS, "blk.%d.attn_rel_bias", MUL_MAT) \
R(ATTN_Q_CLIP, "blk.%d.attn_q_clip", MUL) \
R(ATTN_REL_CLIP, "blk.%d.attn_rel_clip", MUL) \
R(ATTN_SINK_PROJ, "blk.%d.attn_sink_proj", MUL_MAT) \
R(ATTN_Q_INP_NORM, "blk.%d.attn_q_inp_norm", MUL) \
R(ATTN_K_INP_NORM, "blk.%d.attn_k_inp_norm", MUL) \
R(ATTN_V_INP_NORM, "blk.%d.attn_v_inp_norm", MUL) \
R(ATTN_K_CONV, "blk.%d.attn_k_conv", SSM_CONV) \
R(ATTN_V_CONV, "blk.%d.attn_v_conv", SSM_CONV) \
R(ATTN_K_CONV_PROJ, "blk.%d.attn_k_conv_proj", MUL_MAT) \
R(ATTN_V_CONV_PROJ, "blk.%d.attn_v_conv_proj", MUL_MAT) \
R(ATTN_POST_CONV, "blk.%d.attn_post_conv", SSM_CONV) \
R(ATTN_RES_QUERY, "blk.%d.attn_res_query", MUL_MAT) \
R(FFN_GATE_INP, "blk.%d.ffn_gate_inp", MUL_MAT) \
R(FFN_GATE_INP_SHEXP, "blk.%d.ffn_gate_inp_shexp", MUL_MAT) \
R(FFN_NORM, "blk.%d.ffn_norm", MUL) \
R(FFN_POST_NORM, "blk.%d.post_ffw_norm", MUL) \
R(FFN_POST_NORM_1, "blk.%d.post_ffw_norm_1", MUL) \
R(FFN_POST_NORM_2, "blk.%d.post_ffw_norm_2", MUL) \
R(FFN_NORM_ADA_DOWN, "blk.%d.ffn_norm_ada_down", MUL_MAT) \
R(FFN_NORM_ADA_UP, "blk.%d.ffn_norm_ada_up", MUL_MAT) \
R(FFN_PRE_NORM_2, "blk.%d.pre_ffw_norm_2", MUL) \
R(FFN_GATE, "blk.%d.ffn_gate", MUL_MAT) \
R(FFN_DOWN, "blk.%d.ffn_down", MUL_MAT) \
R(FFN_UP, "blk.%d.ffn_up", MUL_MAT) \
R(FFN_ACT, "blk.%d.ffn.act", DIV) \
R(FFN_DOWN_EXP, "blk.%d.ffn_down.%d", COUNT) \
R(FFN_GATE_EXP, "blk.%d.ffn_gate.%d", COUNT) \
R(FFN_UP_EXP, "blk.%d.ffn_up.%d", COUNT) \
R(FFN_NORM_EXPS, "blk.%d.ffn_norm_exps", MUL) \
R(FFN_DOWN_EXPS, "blk.%d.ffn_down_exps", MUL_MAT_ID) \
R(FFN_GATE_EXPS, "blk.%d.ffn_gate_exps", MUL_MAT_ID) \
R(FFN_UP_EXPS, "blk.%d.ffn_up_exps", MUL_MAT_ID) \
R(FFN_GATE_UP_EXPS, "blk.%d.ffn_gate_up_exps", MUL_MAT_ID) \
R(FFN_DOWN_SHEXP, "blk.%d.ffn_down_shexp", MUL_MAT) \
R(FFN_GATE_SHEXP, "blk.%d.ffn_gate_shexp", MUL_MAT) \
R(FFN_UP_SHEXP, "blk.%d.ffn_up_shexp", MUL_MAT) \
R(FFN_DOWN_CHEXPS, "blk.%d.ffn_down_chexps", MUL_MAT_ID) \
R(FFN_GATE_CHEXPS, "blk.%d.ffn_gate_chexps", MUL_MAT_ID) \
R(FFN_UP_CHEXPS, "blk.%d.ffn_up_chexps", MUL_MAT_ID) \
R(FFN_EXP_PROBS_B, "blk.%d.exp_probs_b", ADD) \
R(FFN_EXP_PROBS_B_VL, "blk.%d.exp_probs_b_vl", ADD) \
R(FFN_LATENT_DOWN, "blk.%d.ffn_latent_down", MUL_MAT) \
R(FFN_LATENT_UP, "blk.%d.ffn_latent_up", MUL_MAT) \
R(FFN_POST_CONV, "blk.%d.ffn_post_conv", SSM_CONV) \
R(FFN_RES_QUERY, "blk.%d.ffn_res_query", MUL_MAT) \
R(LOOP_MSG_QUERY, "blk.%d.loop_msg_query", MUL_MAT) \
R(LOOP_Q_CTRL_DOWN, "blk.%d.loop_q_ctrl_down", MUL_MAT) \
R(LOOP_Q_CTRL_GAIN, "blk.%d.loop_q_ctrl_gain", MUL_MAT) \
R(LOOP_Q_CTRL_FORGET, "blk.%d.loop_q_ctrl_forget", MUL_MAT) \
R(LOOP_K_CTRL_DOWN, "blk.%d.loop_k_ctrl_down", MUL_MAT) \
R(LOOP_K_CTRL_GAIN, "blk.%d.loop_k_ctrl_gain", MUL_MAT) \
R(LOOP_K_CTRL_FORGET, "blk.%d.loop_k_ctrl_forget", MUL_MAT) \
R(LOOP_V_CTRL_DOWN, "blk.%d.loop_v_ctrl_down", MUL_MAT) \
R(LOOP_V_CTRL_GAIN, "blk.%d.loop_v_ctrl_gain", MUL_MAT) \
R(LOOP_V_CTRL_FORGET, "blk.%d.loop_v_ctrl_forget", MUL_MAT) \
R(LOOP_FFN_CTRL_DOWN, "blk.%d.loop_ffn_ctrl_down", MUL_MAT) \
R(LOOP_FFN_CTRL_GAIN, "blk.%d.loop_ffn_ctrl_gain", MUL_MAT) \
R(LOOP_FFN_CTRL_FORGET, "blk.%d.loop_ffn_ctrl_forget", MUL_MAT) \
O(STREAM_EMBD, "stream_embd", ADD) \
O(DEPTH_MEM_STATE_WRITE, "depth_mem_state_write", MUL_MAT) \
O(DEPTH_MEM_META_WRITE, "depth_mem_meta_write", MUL_MAT) \
O(DEPTH_MEM_ENTRY_BIAS, "depth_mem_entry_bias", MUL_MAT) \
O(DEPTH_MEM_QUERY, "depth_mem_query", MUL_MAT) \
O(DEPTH_MEM_KEY, "depth_mem_key", MUL_MAT) \
O(DEPTH_MEM_VALUE, "depth_mem_value", MUL_MAT) \
O(DEPTH_MEM_OUT, "depth_mem_out", MUL_MAT) \
O(DEPTH_MEM_ROUTE_STATE, "depth_mem_route_state", MUL_MAT) \
O(DEPTH_MEM_ROUTE_RETR, "depth_mem_route_retr", MUL_MAT) \
O(DEPTH_MEM_ROUTE_DIFF, "depth_mem_route_diff", MUL_MAT) \
O(DEPTH_MEM_ROUTE_HIST, "depth_mem_route_hist", MUL_MAT) \
O(DEPTH_MEM_ROUTE, "depth_mem_route", MUL_MAT) \
O(DEPTH_MEM_STREAM_GATE, "depth_mem_stream_gate", MUL_MAT) \
O(CONT_HIDDEN_STATE, "cont_hidden_state", MUL_MAT) \
O(CONT_HIDDEN_RETR, "cont_hidden_retr", MUL_MAT) \
O(CONT_HIDDEN_DIFF, "cont_hidden_diff", MUL_MAT) \
O(CONT_HIDDEN_ROUTE, "cont_hidden_route", MUL_MAT) \
O(CONT_HIDDEN, "cont_hidden", MUL_MAT) \
O(CONT_OUTPUT, "cont_output", MUL_MAT) \
R(HC_ATTN_MIX, "blk.%d.hc_attn_mix", MUL_MAT) \
R(HC_ATTN_READ, "blk.%d.hc_attn_read", MUL_MAT) \
R(HC_ATTN_WRITE, "blk.%d.hc_attn_write", MUL_MAT) \
R(HC_FFN_MIX, "blk.%d.hc_ffn_mix", MUL_MAT) \
R(HC_FFN_READ, "blk.%d.hc_ffn_read", MUL_MAT) \
R(HC_FFN_WRITE, "blk.%d.hc_ffn_write", MUL_MAT) \
R(ATTN_PASS_LORA_DOWN, "blk.%d.attn_pass_lora_down", MUL_MAT) \
R(ATTN_PASS_LORA_UP, "blk.%d.attn_pass_lora_up", MUL_MAT) \
R(ATTN_PASS_GATE, "blk.%d.attn_pass_gate", MUL) \
R(FFN_EXP_EMBD, "blk.%d.ffn_exp_embd", GET_ROWS) \
R(FFN_PRE_EXP_NORM, "blk.%d.ffn_pre_exp_norm", MUL) \
R(FFN_POST_EXP_NORM, "blk.%d.ffn_post_exp_norm", MUL) \
R(FFN_RESID_ALPHA, "blk.%d.ffn_resid_alpha", MUL) \
R(FFN_RESID_BETA, "blk.%d.ffn_resid_beta", MUL) \
R(ATTN_Q_NORM, "blk.%d.attn_q_norm", MUL) \
R(ATTN_K_NORM, "blk.%d.attn_k_norm", MUL) \
R(LAYER_OUT_NORM, "blk.%d.layer_output_norm", MUL) \
R(LAYER_OUT_SCALE, "blk.%d.layer_output_scale", MUL) \
R(ATTN_VRES_LAMBDA, "blk.%d.attn_vres_lambda", MUL) \
I(PER_LAYER_TOKEN_EMBD, "per_layer_token_embd", GET_ROWS) \
R(PER_LAYER_MODEL_PROJ, "per_layer_model_proj", MUL_MAT) \
R(PER_LAYER_INP_GATE, "blk.%d.inp_gate", MUL_MAT) \
R(PER_LAYER_PROJ, "blk.%d.proj", MUL_MAT) \
R(PER_LAYER_PROJ_NORM, "per_layer_proj_norm", MUL) \
R(PER_LAYER_POST_NORM, "blk.%d.post_norm", MUL) \
O(ALTUP_PROJ, "altup_proj", MUL_MAT) \
O(ALTUP_UNEMBD_PROJ, "altup_unembd_proj", MUL_MAT) \
R(ALTUP_CORRECT_COEF, "blk.%d.altup_correct_coef", MUL_MAT) \
R(ALTUP_CORRECT_SCALE, "blk.%d.altup_correct_scale", MUL) \
R(ALTUP_PREDICT_COEF, "blk.%d.altup_predict_coef", MUL_MAT) \
R(ALTUP_ROUTER, "blk.%d.altup_router", MUL_MAT) \
R(ALTUP_ROUTER_NORM, "blk.%d.altup_router_norm", MUL) \
R(LAUREL_L, "blk.%d.laurel_l", MUL_MAT) \
R(LAUREL_R, "blk.%d.laurel_r", MUL_MAT) \
R(LAUREL_POST_NORM, "blk.%d.laurel_post_norm", MUL) \
R(SSM_IN, "blk.%d.ssm_in", MUL_MAT) \
R(SSM_CONV1D, "blk.%d.ssm_conv1d", SSM_CONV) \
R(SSM_X, "blk.%d.ssm_x", MUL_MAT) \
R(SSM_DT, "blk.%d.ssm_dt", MUL_MAT) \
R(SSM_DT_NORM, "blk.%d.ssm_dt_norm", MUL) \
R(SSM_A, "blk.%d.ssm_a", SSM_SCAN) \
R(SSM_A_NOSCAN, "blk.%d.ssm_a", MUL) \
R(SSM_B_NORM, "blk.%d.ssm_b_norm", MUL) \
R(SSM_C_NORM, "blk.%d.ssm_c_norm", MUL) \
R(SSM_D, "blk.%d.ssm_d", MUL) \
R(SSM_NORM, "blk.%d.ssm_norm", MUL) \
R(SSM_OUT, "blk.%d.ssm_out", MUL_MAT) \
R(SSM_BETA_ALPHA, "blk.%d.ssm_ba", MUL_MAT) \
R(SSM_ALPHA, "blk.%d.ssm_alpha", MUL_MAT) \
R(SSM_CONV1D_Q, "blk.%d.ssm_conv1d_q", MUL) \
R(SSM_CONV1D_K, "blk.%d.ssm_conv1d_k", MUL) \
R(SSM_CONV1D_V, "blk.%d.ssm_conv1d_v", MUL) \
R(SSM_F_A, "blk.%d.ssm_f_a", MUL_MAT) \
R(SSM_F_B, "blk.%d.ssm_f_b", MUL_MAT) \
R(SSM_BETA, "blk.%d.ssm_beta", MUL_MAT) \
R(SSM_RDA, "blk.%d.ssm_rda", MUL_MAT) \
R(SSM_G_A, "blk.%d.ssm_g_a", MUL_MAT) \
R(SSM_G_B, "blk.%d.ssm_g_b", MUL_MAT) \
R(SSM_G, "blk.%d.ssm_g", MUL_MAT) \
R(ATTN_RES_SCORE, "blk.%d.attn_res_score", MUL) \
R(FFN_RES_SCORE, "blk.%d.ffn_res_score", MUL) \
O(OUTPUT_RES_SCORE, "output_res_score", MUL) \
R(FFN_ROUTED_DOWN, "blk.%d.ffn_routed_down", MUL_MAT) \
R(FFN_ROUTED_UP, "blk.%d.ffn_routed_up", MUL_MAT) \
R(FFN_ROUTED_NORM, "blk.%d.ffn_routed_norm", MUL) \
I(VALUE_EMBD, "value_embd", GET_ROWS) \
R(ATTN_VE_GATE, "blk.%d.attn_ve_gate", MUL_MAT) \
R(ATTN_XSA_ALPHA, "blk.%d.attn_xsa_alpha", MUL) \
R(ATTN_RESID_SCALE, "blk.%d.attn_resid_scale", MUL) \
R(FFN_RESID_SCALE, "blk.%d.ffn_resid_scale", MUL) \
R(MUDD_DOWN, "blk.%d.mudd_down", MUL_MAT) \
R(MUDD_UP, "blk.%d.mudd_up", MUL_MAT) \
R(TIME_MIX_W0, "blk.%d.time_mix_w0", ADD) \
R(TIME_MIX_W1, "blk.%d.time_mix_w1", MUL_MAT) \
R(TIME_MIX_W2, "blk.%d.time_mix_w2", MUL_MAT) \
R(TIME_MIX_A0, "blk.%d.time_mix_a0", ADD) \
R(TIME_MIX_A1, "blk.%d.time_mix_a1", MUL_MAT) \
R(TIME_MIX_A2, "blk.%d.time_mix_a2", MUL_MAT) \
R(TIME_MIX_V0, "blk.%d.time_mix_v0", ADD) \
R(TIME_MIX_V1, "blk.%d.time_mix_v1", MUL_MAT) \
R(TIME_MIX_V2, "blk.%d.time_mix_v2", MUL_MAT) \
R(TIME_MIX_G1, "blk.%d.time_mix_g1", MUL_MAT) \
R(TIME_MIX_G2, "blk.%d.time_mix_g2", MUL_MAT) \
R(TIME_MIX_K_K, "blk.%d.time_mix_k_k", MUL) \
R(TIME_MIX_K_A, "blk.%d.time_mix_k_a", MUL) \
R(TIME_MIX_R_K, "blk.%d.time_mix_r_k", MUL) \
R(TIME_MIX_LERP_X, "blk.%d.time_mix_lerp_x", MUL) \
R(TIME_MIX_LERP_W, "blk.%d.time_mix_lerp_w", ADD) \
R(TIME_MIX_LERP_K, "blk.%d.time_mix_lerp_k", ADD) \
R(TIME_MIX_LERP_V, "blk.%d.time_mix_lerp_v", ADD) \
R(TIME_MIX_LERP_R, "blk.%d.time_mix_lerp_r", ADD) \
R(TIME_MIX_LERP_G, "blk.%d.time_mix_lerp_g", ADD) \
R(TIME_MIX_LERP_FUSED, "blk.%d.time_mix_lerp_fused", ADD) \
R(TIME_MIX_FIRST, "blk.%d.time_mix_first", RWKV_WKV6) \
R(TIME_MIX_DECAY, "blk.%d.time_mix_decay", ADD) \
R(TIME_MIX_DECAY_W1, "blk.%d.time_mix_decay_w1", MUL_MAT) \
R(TIME_MIX_DECAY_W2, "blk.%d.time_mix_decay_w2", MUL_MAT) \
R(TIME_MIX_KEY, "blk.%d.time_mix_key", MUL_MAT) \
R(TIME_MIX_VALUE, "blk.%d.time_mix_value", MUL_MAT) \
R(TIME_MIX_RECEPTANCE, "blk.%d.time_mix_receptance", MUL_MAT) \
R(TIME_MIX_GATE, "blk.%d.time_mix_gate", MUL_MAT) \
R(TIME_MIX_LN, "blk.%d.time_mix_ln", MUL) \
R(TIME_MIX_OUTPUT, "blk.%d.time_mix_output", MUL_MAT) \
R(CHANNEL_MIX_LERP_K, "blk.%d.channel_mix_lerp_k", MUL) \
R(CHANNEL_MIX_LERP_R, "blk.%d.channel_mix_lerp_r", MUL) \
R(CHANNEL_MIX_KEY, "blk.%d.channel_mix_key", MUL_MAT) \
R(CHANNEL_MIX_RECEPTANCE, "blk.%d.channel_mix_receptance", MUL_MAT) \
R(CHANNEL_MIX_VALUE, "blk.%d.channel_mix_value", MUL_MAT) \
R(ATTN_Q_A, "blk.%d.attn_q_a", MUL_MAT) \
R(ATTN_Q_B, "blk.%d.attn_q_b", MUL_MAT) \
R(ATTN_KV_A_MQA, "blk.%d.attn_kv_a_mqa", MUL_MAT) \
R(ATTN_KV_B, "blk.%d.attn_kv_b", MUL_MAT) \
R(ATTN_KV, "blk.%d.attn_kv", MUL_MAT) \
R(ATTN_KV_NORM, "blk.%d.attn_kv_a_norm", MUL) \
R(ATTN_OUT_A, "blk.%d.attn_output_a", MUL_MAT) \
R(ATTN_OUT_B, "blk.%d.attn_output_b", MUL_MAT) \
R(ATTN_K_B, "blk.%d.attn_k_b", MUL_MAT) \
R(ATTN_V_B, "blk.%d.attn_v_b", MUL_MAT) \
R(ATTN_Q_A_NORM, "blk.%d.attn_q_a_norm", MUL) \
R(ATTN_KV_A_NORM, "blk.%d.attn_kv_a_norm", MUL) \
O(HC_HEAD_FN, "output_hc_fn", MUL_MAT) \
O(HC_HEAD_BASE, "output_hc_base", ADD) \
O(HC_HEAD_SCALE, "output_hc_scale", MUL) \
O(HC_HEAD_NORM, "output_hc_norm", MUL) \
O(HC_HEAD_DOWN, "output_hc_down", MUL_MAT) \
O(HC_HEAD_UP, "output_hc_up", MUL_MAT) \
R(HC_ATTN_FN, "blk.%d.hc_attn_fn", MUL_MAT) \
R(HC_ATTN_BASE, "blk.%d.hc_attn_base", ADD) \
R(HC_ATTN_SCALE, "blk.%d.hc_attn_scale", MUL) \
R(HC_FFN_FN, "blk.%d.hc_ffn_fn", MUL_MAT) \
R(HC_FFN_BASE, "blk.%d.hc_ffn_base", ADD) \
R(HC_FFN_SCALE, "blk.%d.hc_ffn_scale", MUL) \
R(HC_ATTN_NORM, "blk.%d.hc_attn_norm", MUL) \
R(HC_ATTN_DOWN, "blk.%d.hc_attn_down", MUL_MAT) \
R(HC_ATTN_UP, "blk.%d.hc_attn_up", MUL_MAT) \
R(HC_ATTN_INJECT, "blk.%d.hc_attn_inject", MUL_MAT) \
R(HC_FFN_NORM, "blk.%d.hc_ffn_norm", MUL) \
R(HC_FFN_DOWN, "blk.%d.hc_ffn_down", MUL_MAT) \
R(HC_FFN_UP, "blk.%d.hc_ffn_up", MUL_MAT) \
R(HC_FFN_INJECT, "blk.%d.hc_ffn_inject", MUL_MAT) \
R(HC_ATTN_DOWN_INJECT, "blk.%d.hc_attn_down_inject", MUL_MAT) \
R(HC_FFN_DOWN_INJECT, "blk.%d.hc_ffn_down_inject", MUL_MAT) \
R(ATTN_QKV_GATE, "blk.%d.attn_qkv_gate", MUL_MAT) \
R(SSM_BETA_ALPHA_CAT, "blk.%d.ssm_beta_alpha", MUL_MAT) \
R(PLE_KEY, "blk.%d.ple_key", MUL_MAT) \
R(PLE_VALUE, "blk.%d.ple_value", MUL_MAT) \
R(PLE_NORM_KEY, "blk.%d.ple_norm_key", MUL) \
R(PLE_NORM_QUERY, "blk.%d.ple_norm_query", MUL) \
R(PLE_NORM_CONV, "blk.%d.ple_norm_conv", MUL) \
R(PLE_CONV1D, "blk.%d.ple_conv1d", SSM_CONV) \
R(ATTN_COMPRESSOR_WKV, "blk.%d.attn_compressor_kv", MUL_MAT) \
R(ATTN_COMPRESSOR_WGATE, "blk.%d.attn_compressor_gate", MUL_MAT) \
R(ATTN_COMPRESSOR_APE, "blk.%d.attn_compressor_ape", GET_ROWS) \
R(ATTN_COMPRESSOR_NORM, "blk.%d.attn_compressor_norm", MUL) \
R(ATTN_SUB_NORM, "blk.%d.attn_sub_norm", MUL) \
R(FFN_SUB_NORM, "blk.%d.ffn_sub_norm", MUL) \
R(DEC_ATTN_NORM, "dec.blk.%d.attn_norm", MUL) \
R(DEC_ATTN_Q, "dec.blk.%d.attn_q", MUL_MAT) \
R(DEC_ATTN_K, "dec.blk.%d.attn_k", MUL_MAT) \
R(DEC_ATTN_V, "dec.blk.%d.attn_v", MUL_MAT) \
R(DEC_ATTN_OUT, "dec.blk.%d.attn_o", MUL_MAT) \
R(DEC_ATTN_REL_B, "dec.blk.%d.attn_rel_b", GET_ROWS) \
R(DEC_CROSS_ATTN_NORM, "dec.blk.%d.cross_attn_norm", MUL) \
R(DEC_CROSS_ATTN_NORM_KV, "dec.blk.%d.cross_attn_norm_kv", MUL) \
R(DEC_CROSS_ATTN_Q, "dec.blk.%d.cross_attn_q", MUL_MAT) \
R(DEC_CROSS_ATTN_K, "dec.blk.%d.cross_attn_k", MUL_MAT) \
R(DEC_CROSS_ATTN_V, "dec.blk.%d.cross_attn_v", MUL_MAT) \
R(DEC_CROSS_ATTN_OUT, "dec.blk.%d.cross_attn_o", MUL_MAT) \
R(DEC_CROSS_ATTN_REL_B, "dec.blk.%d.cross_attn_rel_b", NONE) \
R(DEC_FFN_NORM, "dec.blk.%d.ffn_norm", MUL) \
R(DEC_FFN_GATE, "dec.blk.%d.ffn_gate", MUL_MAT) \
R(DEC_FFN_DOWN, "dec.blk.%d.ffn_down", MUL_MAT) \
R(DEC_FFN_UP, "dec.blk.%d.ffn_up", MUL_MAT) \
O(DEC_OUTPUT_NORM, "dec.output_norm", MUL) \
R(ENC_ATTN_NORM, "enc.blk.%d.attn_norm", MUL) \
R(ENC_ATTN_Q, "enc.blk.%d.attn_q", MUL_MAT) \
R(ENC_ATTN_K, "enc.blk.%d.attn_k", MUL_MAT) \
R(ENC_ATTN_V, "enc.blk.%d.attn_v", MUL_MAT) \
R(ENC_ATTN_OUT, "enc.blk.%d.attn_o", MUL_MAT) \
R(ENC_ATTN_REL_B, "enc.blk.%d.attn_rel_b", GET_ROWS) \
R(ENC_FFN_NORM, "enc.blk.%d.ffn_norm", MUL) \
R(ENC_FFN_GATE, "enc.blk.%d.ffn_gate", MUL_MAT) \
R(ENC_FFN_DOWN, "enc.blk.%d.ffn_down", MUL_MAT) \
R(ENC_FFN_UP, "enc.blk.%d.ffn_up", MUL_MAT) \
O(ENC_OUTPUT_NORM, "enc.output_norm", MUL) \
O(CLS, "cls", MUL_MAT) \
O(CLS_OUT, "cls.output", MUL_MAT) \
O(CLS_NORM, "cls.norm", MUL) \
O(DECISION_HIDDEN_NORM, "decision.hidden_norm", MUL) \
O(DECISION_PROJ_MEMORY, "decision.proj_memory", MUL_MAT) \
O(DECISION_PROJ_QUESTION, "decision.proj_question", MUL_MAT) \
O(DECISION_PROJ_OPTION_QUESTION, "decision.proj_option_question", MUL_MAT) \
O(DECISION_PROJ_GLOBAL, "decision.proj_global", MUL_MAT) \
O(DECISION_PROJ_OPTION_CONTEXT, "decision.proj_option_context", MUL_MAT) \
O(DECISION_PROJ_OPTION_LEXICAL, "decision.proj_option_lexical", MUL_MAT) \
O(DECISION_OPTION_SUMMARY_NORM, "decision.option_summary_norm", MUL) \
O(DECISION_FIELD_NORM, "decision.field_norm", MUL) \
O(DECISION_OPTION_NORM, "decision.option_norm", MUL) \
O(DECISION_SCALES, "decision.scales", MUL) \
O(DECISION_SCORER, "decision.scorer", MUL_MAT) \
O(DECISION_SCORER_OUT, "decision.scorer_out", MUL_MAT) \
O(DECISION_QUERY_NORM, "decision.query_norm", MUL) \
O(DECISION_KEY, "decision.key", MUL_MAT) \
O(DECISION_QUERY, "decision.query", MUL_MAT) \
O(DECISION_OPTION_MLP, "decision.option_mlp", MUL_MAT) \
O(DECISION_QUERY_MLP, "decision.query_mlp", MUL_MAT) \
R(CONV1D, "conv1d", IM2COL) \
R(CONVNEXT_DW, "convnext.%d.dw", IM2COL) \
R(CONVNEXT_NORM, "convnext.%d.norm", MUL) \
R(CONVNEXT_PW1, "convnext.%d.pw1", MUL_MAT) \
R(CONVNEXT_PW2, "convnext.%d.pw2", MUL_MAT) \
R(CONVNEXT_GAMMA, "convnext.%d.gamma", MUL) \
R(POS_NET_CONV1, "posnet.%d.conv1", IM2COL) \
R(POS_NET_CONV2, "posnet.%d.conv2", IM2COL) \
R(POS_NET_NORM, "posnet.%d.norm", MUL) \
R(POS_NET_NORM1, "posnet.%d.norm1", MUL) \
R(POS_NET_NORM2, "posnet.%d.norm2", MUL) \
R(POS_NET_ATTN_NORM, "posnet.%d.attn_norm", MUL) \
R(POS_NET_ATTN_Q, "posnet.%d.attn_q", MUL_MAT) \
R(POS_NET_ATTN_K, "posnet.%d.attn_k", MUL_MAT) \
R(POS_NET_ATTN_V, "posnet.%d.attn_v", MUL_MAT) \
R(POS_NET_ATTN_OUT, "posnet.%d.attn_output", MUL_MAT) \
R(SHORTCONV_CONV, "blk.%d.shortconv.conv", SSM_CONV) \
R(SHORTCONV_INPROJ, "blk.%d.shortconv.in_proj", MUL_MAT) \
R(SHORTCONV_OUTPROJ, "blk.%d.shortconv.out_proj", MUL_MAT) \
R(VISEXP_ATTN_QKV, "blk.%d.vis_attn_qkv", MUL_MAT) \
R(VISEXP_ATTN_OUT, "blk.%d.vis_attn_output", MUL_MAT) \
R(VISEXP_FFN_GATE, "blk.%d.vis_gate", MUL_MAT) \
R(VISEXP_FFN_DOWN, "blk.%d.vis_down", MUL_MAT) \
R(VISEXP_FFN_UP, "blk.%d.vis_up", MUL_MAT) \
R(INDEXER_K_NORM, "blk.%d.indexer.k_norm", MUL) \
R(INDEXER_PROJ, "blk.%d.indexer.proj", MUL_MAT) \
R(INDEXER_ATTN_K, "blk.%d.indexer.attn_k", MUL_MAT) \
R(INDEXER_ATTN_Q_B, "blk.%d.indexer.attn_q_b", MUL_MAT) \
R(INDEXER_Q_PROJ, "blk.%d.indexer.q_proj", MUL_MAT) \
R(INDEXER_K_PROJ, "blk.%d.indexer.k_proj", MUL_MAT) \
R(INDEXER_Q_NORM, "blk.%d.indexer.q_norm", MUL) \
R(INDEXER_SSMAX, "blk.%d.indexer.ssmax", MUL) \
R(INDEXER_COMPRESSOR_WKV, "blk.%d.indexer_compressor_kv", MUL_MAT) \
R(INDEXER_COMPRESSOR_WGATE, "blk.%d.indexer_compressor_gate", MUL_MAT) \
R(INDEXER_COMPRESSOR_APE, "blk.%d.indexer_compressor_ape", GET_ROWS) \
R(INDEXER_COMPRESSOR_NORM, "blk.%d.indexer_compressor_norm", MUL) \
R(INDEXER_KPOOL_GATE, "blk.%d.indexer_compressor_gate", MUL_MAT) \
R(INDEXER_KPOOL_APE, "blk.%d.indexer_compressor_ape", ADD) \
R(INDEXER_KPOOL_VALUE, "blk.%d.indexer_compressor_value", MUL_MAT) \
R(FFN_GATE_TID2EID, "blk.%d.ffn_gate_tid2eid", GET_ROWS) \
R(NEXTN_PROJ_PRE, "nextn.pre_projection", MUL_MAT) \
O(NEXTN_PROJ_POST, "nextn.post_projection", MUL_MAT) \
R(NEXTN_EH_PROJ, "blk.%d.nextn.eh_proj", MUL_MAT) \
R(NEXTN_EMBED_TOKENS, "blk.%d.nextn.embed_tokens", GET_ROWS) \
R(NEXTN_ENORM, "blk.%d.nextn.enorm", MUL) \
R(NEXTN_HNORM, "blk.%d.nextn.hnorm", MUL) \
R(NEXTN_SHARED_HEAD_HEAD, "blk.%d.nextn.shared_head_head", MUL_MAT) \
R(NEXTN_SHARED_HEAD_NORM, "blk.%d.nextn.shared_head_norm", MUL) \
R(NEXTN_HC_HEAD_NORM, "blk.%d.nextn.hc_head_norm", MUL) \
R(NEXTN_HC_HEAD_DOWN, "blk.%d.nextn.hc_head_down", MUL_MAT) \
R(NEXTN_HC_HEAD_UP, "blk.%d.nextn.hc_head_up", MUL_MAT) \
I(MASKED_EMBD_CENTROIDS, "masked_embd_centroids", NONE) \
I(MASKED_EMBD_ORDERING, "masked_embd_ordering", NONE) \
R(HRM_Z_L_INIT, "hrm.z_l_init", ADD) \
O(FC, "fc", MUL_MAT) \
O(D2T, "d2t", SET_ROWS) \
O(DSPARK_MARKOV_W1, "markov_w1", GET_ROWS) \
O(DSPARK_MARKOV_W2, "markov_w2", MUL_MAT) \
O(DSPARK_CONF_PROJ, "conf_proj", MUL_MAT) \
O(DSPARK_JOINT_PROJ, "joint_proj", MUL_MAT) \
I(DSPARK_MASK_EMBD, "mask_embd", GET_ROWS) \
O(DSPARK_MARKOV_CTX_MIX, "markov_ctx_mix", MUL_MAT) \
O(DSPARK_MARKOV_CTX_NORM, "markov_ctx_norm", MUL) \
R(ENGRAM_KV, "blk.%d.engram_kv", MUL_MAT) \
R(ENGRAM_GATE, "blk.%d.engram_gate", MUL) \
R(ENGRAM_KV_B, "blk.%d.engram_kv_b", ADD) \
R(ENGRAM_LOOKUP_NORM, "blk.%d.engram_lookup_norm", MUL) \
R(ENGRAM_PRE_GAMMA, "blk.%d.engram_pre_gamma", MUL) \
R(ENGRAM_HC_SCALE, "blk.%d.engram_hc_scale", ADD) \
R(DFLASH_ATTN_CONV_BASE, "blk.%d.attn_conv_base", MUL) \
R(DFLASH_ATTN_CONV_PROJ, "blk.%d.attn_conv_proj", MUL_MAT) \
R(DFLASH_FFN_CONV_BASE, "blk.%d.ffn_conv_base", MUL) \
R(DFLASH_FFN_CONV_PROJ, "blk.%d.ffn_conv_proj", MUL_MAT) \
O(DFLASH_SELECTOR_PREV, "selector_predecessor", GET_ROWS) \
O(DFLASH_SELECTOR_NEXT, "selector_successor", GET_ROWS) \
O(DFLASH_SELECTOR_HIDDEN, "selector_hidden", MUL_MAT) \
R(DFLASH_CTX_MIX, "blk.%d.ctx_mix", MUL_MAT) \
R(DFLASH_CTX_NORM, "blk.%d.ctx_norm", MUL) \
R(DFLASH_ATTN_K_CTX, "blk.%d.attn_k_ctx", MUL_MAT) \
R(DFLASH_ATTN_V_CTX, "blk.%d.attn_v_ctx", MUL_MAT) \
R(DFLASH_ATTN_K_CTX_NORM, "blk.%d.attn_k_ctx_norm", MUL) \
O(LILICORR_TOKEN_PROJ, "lilicorr.token_proj", MUL_MAT) \
O(LILICORR_PASS_HIDDEN_PROJ, "lilicorr.pass_hidden_proj", MUL_MAT) \
O(LILICORR_SLOT_EMBD, "lilicorr.slot_embedding", ADD) \
O(LILICORR_RANK_EMBD, "lilicorr.rank_embedding", ADD) \
O(LILICORR_ATTN_BIAS, "lilicorr.attention_bias", ADD) \
O(LILICORR_CONTEXT_PROJ, "lilicorr.context_proj", MUL_MAT) \
R(LILICORR_ATTN_IN_PROJ, "lilicorr.layers.%d.attn.in_proj", MUL_MAT) \
O(LILICORR_OUTPUT_NORM, "lilicorr.output_norm", MUL) \
O(LILICORR_ANCHOR_NORM, "lilicorr.anchor_norm", MUL) \
O(LILICORR_FACTOR_INPUT_PROJ, "lilicorr.factor_input_proj", MUL_MAT) \
O(LILICORR_OUT_HEAD, "lilicorr.out_head", MUL_MAT) \
O(LILICORR_IN_HEAD, "lilicorr.in_head", MUL_MAT) \
O(LILICORR_ANCHOR_OUT_HEAD, "lilicorr.anchor_out_head", MUL_MAT) \
R(CCA_CONV_GRP, "blk.%d.cca_conv_grp", MUL_MAT) \
R(CCA_TEMP, "blk.%d.cca_temp", MUL) \
R(RES_SCALE_IN, "res_scale_in", MUL) \
R(ATTN_RES_SCALE_HS, "blk.%d.attn_res_scale_hs", MUL) \
R(FFN_RES_SCALE_HS, "blk.%d.ffn_res_scale_hs", MUL) \
R(ROUTER_EDA, "blk.%d.ffn_router_eda", MUL) \
R(ROUTER_NORM, "blk.%d.ffn_router_norm", MUL) \
R(ROUTER_FC1, "blk.%d.ffn_router_fc1", MUL_MAT) \
R(ROUTER_FC2, "blk.%d.ffn_router_fc2", MUL_MAT) \
R(ROUTER_OUT, "blk.%d.ffn_router_out", MUL_MAT) \
R(ATTN_V_GATE, "blk.%d.attn_v_gate", MUL_MAT) \
R(ATTN_V_EXPS, "blk.%d.attn_v_exps", MUL_MAT_ID)

#define X(id, ...) LLM_ARCH_##id,
enum llm_arch { LLM_ARCH_LIST(X) };
#undef X

#define X(id, ...) LLM_KV_##id,
enum llm_kv { LLM_KV_LIST(X) };
#undef X

#define X(id, ...) LLM_TENSOR_##id,
enum llm_tensor { LLM_TENSOR_LIST(X, X, X) };
#undef X

enum llm_tensor_layer {
    LLM_TENSOR_LAYER_INPUT,
    LLM_TENSOR_LAYER_REPEATING,
    LLM_TENSOR_LAYER_OUTPUT,
};

struct LLM_KV {
    LLM_KV(llm_arch arch, const char * suffix = nullptr);

    llm_arch arch;
    const char * suffix;

    std::string operator()(llm_kv kv) const;
};

struct LLM_TN_IMPL {
    const llm_arch arch;
    const llm_tensor tensor;
    const char * const suffix;
    const int bid;
    const int xid;

    LLM_TN_IMPL(llm_arch arch, llm_tensor tensor, const char * suffix, int bid, int xid);

    // name[.suffix], e.g. "blk.3.attn_norm.weight"
    std::string str() const;

    operator std::string() const { return str(); }

    friend bool operator==(const std::string & s, const LLM_TN_IMPL & tn) { return s == tn.str(); }
    friend bool operator!=(const std::string & s, const LLM_TN_IMPL & tn) { return s != tn.str(); }
};

struct LLM_TN {
    LLM_TN(llm_arch arch) : arch(arch) {}

    llm_arch arch;

    LLM_TN_IMPL operator()(llm_tensor tensor, const char * suffix, int bid = -1, int xid = -1) const {
        return LLM_TN_IMPL(arch, tensor, suffix, bid, xid);
    }

    LLM_TN_IMPL operator()(llm_tensor tensor, int bid = -1, int xid = -1) const {
        return LLM_TN_IMPL(arch, tensor, nullptr, bid, xid);
    }
};

struct llm_tensor_info {
    llm_tensor_layer layer;
    ggml_op op;
};

std::vector<llm_arch> llm_arch_all();

const char * llm_arch_name(llm_arch arch);

llm_arch llm_arch_from_string(const std::string & name);

// throws std::out_of_range for a tensor without info
const llm_tensor_info & llm_tensor_info_for(llm_tensor tensor);

bool llm_arch_is_recurrent(const llm_arch & arch);
bool llm_arch_is_hybrid(const llm_arch & arch);
bool llm_arch_is_diffusion(const llm_arch & arch);
bool llm_arch_supports_sm_tensor(const llm_arch & arch);
bool llm_arch_supports_rs_rollback(const llm_arch & arch);
bool llm_arch_supports_mixed_batch(const llm_arch & arch);
bool llm_arch_mmid_down_bf16(const llm_arch & arch);
