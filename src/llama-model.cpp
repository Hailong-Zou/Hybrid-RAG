#include "llama-model.h"
#include "llama-stream.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-kv-cache-cluster.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <future>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>


struct llama_paging_observation {
    const char * action;
    int first, last, advice;
    bool enabled;
    int64_t start = 0, before = -1;
    static int64_t available() {
        FILE * f = std::fopen("/proc/meminfo", "r");
        if (!f) return -1;
        char line[256];
        unsigned long long kb;
        int64_t result = -1;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { result = kb * 1024; break; }
        }
        std::fclose(f);
        return result;
    }
    llama_paging_observation(const char * op, int lo, int hi, int hint = -1) :
        action(op), first(lo), last(hi), advice(hint) {
        const char * e = std::getenv("LLAMA_LAYER_PAGING_TRACE");
        enabled = e && std::strcmp(e, "1") == 0;
        if (enabled) { start = ggml_time_us(); before = available(); }
    }
    ~llama_paging_observation() {
        if (!enabled) return;
        const auto after = available();
        const auto end = ggml_time_us();
        std::fprintf(stderr, "LAYER_PAGING_EVENT action=%s first=%d last=%d advice=%d "
            "start_mono_us=%lld end_mono_us=%lld MemAvailable_before_B=%lld MemAvailable_after_B=%lld "
            "completion=attempt_observed_not_physical_eviction_proof\n", action, first, last, advice,
            (long long) start, (long long) end, (long long) before, (long long) after);
    }
};

static bool llama_repack_single_slot_requested() {
    const char * env = std::getenv("LLAMA_REPACK_SINGLE_SLOT");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

static bool llama_repack_single_slot_for_buft(ggml_backend_buffer_type_t buft) {
    if (!llama_repack_single_slot_requested() || buft == nullptr) {
        return false;
    }
    const char * name = ggml_backend_buft_name(buft);
    return name != nullptr &&
            std::strstr(name, "HTP") != nullptr &&
            std::strstr(name, "REPACK") != nullptr;
}

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_MELLUM:
            return new llama_model_mellum(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_QWEN3MOE:
            return new llama_model_qwen3moe(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return new llama_model_gemma4_assistant(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_COHERE2MOE:
            return new llama_model_cohere2moe(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_DEEPSEEK4:
            return new llama_model_deepseek4(params);
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_MINICPM:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_HY_V3:
            return new llama_model_hy_v3(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_QWEN35MOE:
            return new llama_model_qwen35moe(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_EAGLE3:
            return new llama_model_eagle3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    llama_model * model = llama_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llm_arch_supports_sm_tensor(arch)) {
            throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'");
        }
    }

    return model;
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    const std::string tensor_name = tensor->name;

    static const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    static const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    static const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv.weight");
    static const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    static const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    static const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    static const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    static const std::regex pattern_kv_cache        ("cache_(k|v)_l\\d*");
    static const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    static const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output.weight");
    static const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    static const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");

    static const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    static const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a");
    static const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    static const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    static const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    static const std::regex pattern_r_cache         ("cache_r_l\\d*");
    static const std::regex pattern_s_cache         ("cache_s_l\\d*");
    static const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    static const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");

    static const std::regex pattern_ffn_up_gate_weight("blk\\.\\d*\\.ffn_(up|gate)(_exps)?.weight");
    static const std::regex pattern_ffn_up_gate_bias  ("blk\\.\\d*\\.ffn_(up|gate)(_exps)?.bias");
    static const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps)?.weight");
    static const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps)?.weight");
    static const std::regex pattern_ffn_down_bias     ("blk\\.\\d*\\.ffn_down.bias");
    static const std::regex pattern_ffn_down_exps_bias("blk\\.\\d*\\.ffn_down_exps.bias");

    static const std::regex pattern_output_weight("output\\.weight");
    static const std::regex pattern_output_bias  ("output\\.bias");

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation
    };

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "") -> tensor_config {
        // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
        //     count only the same type of previous layers to avoid this
        auto get_il_eff = [&](const size_t il){
            size_t ret = 0;
            const bool il_is_recr = hparams.is_recr(il);
            const bool il_is_swa  = hparams.is_swa(il);
            for (size_t il_prev = 0; il_prev < il; il_prev++) {
                ret += hparams.is_recr(il_prev) == il_is_recr && hparams.is_swa(il_prev) == il_is_swa;
            }
            return ret;
        };

        uint32_t il;
        std::string prefix;
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            rotation = get_il_eff(il) % ud->n_devices;
        } else if (tensor_name.substr(0, 6) == "cache_") {
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff(il) % ud->n_devices;
        } else {
            il = 0;
            rotation = hparams.n_layer() % ud->n_devices;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation};
    };

    auto get_tensor_config = [&]() -> tensor_config {
        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL);
        }

        // output
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<std::pair<int64_t, uint32_t>> {
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE) {
            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;

            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2}, {value_dim, 1}};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_attn_gate_weight) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return {{key_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {{n_k_heads * head_v_dim * head_v_dim, head_ratio}};
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
                const int64_t n_ff_exp = hparams.n_ff_exp;
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }

        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
            const int64_t n_embd      = hparams.n_embd;
            const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
            GGML_ASSERT(hparams.n_embd_k_gqa() == n_embd_gqa);
            GGML_ASSERT(tensor->ne[axis] == n_embd + 2*n_embd_gqa);
            return {{n_embd, 1}, {n_embd_gqa, 2}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            const int64_t n_ff_exp = hparams.n_ff_exp;
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {{n_ff_exp, 2}};
        }
        return {{tensor->ne[axis], 1}};
    };

    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        // for better performance it may make sense to round up blck_size to a higher power of 2 so that more efficient kernels can be used
        if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim        = hparams.ssm_d_state;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * (hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // to handle head sizes like 80, only increase granularity while it doesn't cause underutilization
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*ud->n_devices < n_embd_q) {
                blck_size_perf *= 2;
            }

            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                return {std::lcm(n_embd_q, blck_size_perf)/n_embd_q * n_gqa};
            }

            const int64_t granularity_q = std::lcm(n_embd_q, blck_size_perf);
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE) {
                    return {std::lcm(2*n_embd_q, blck_size_perf)};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias) ||
                std::regex_match(tensor_name, pattern_kv_cache)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
                GGML_ASSERT(segments.size() == 2);
                return {granularity_q, granularity_kv};
            }
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_gate_weight) || std::regex_match(tensor_name, pattern_ffn_up_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) || std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            const int64_t blck_size_perf = std::lcm(blck_size, 128);
            GGML_ASSERT(segments.size() == 1);
            return {blck_size_perf};
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));
    tensor_config tc = get_tensor_config();
    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);
        const float * tensor_split = ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }
        const std::vector<std::pair<int64_t, uint32_t>> segments = get_split_segments(split_state.axis, tc.il);
        const std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t  ne_s = segments[is].first;
            const uint32_t nr_s = segments[is].second;
            const int64_t  g_s  = granularity[is];
            int64_t low = 0;
            size_t j = 0;
            for (; j < ud->n_devices - 1; j++) {
                int64_t high = tensor_split_scan.back() == 0.0f ?
                    ne_s * (j+1)/ud->n_devices : ne_s * tensor_split_scan[j]/tensor_split_scan.back();
                if (high % g_s != 0) {
                    high -= high % g_s;
                }
                split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = high - low;
                low = high;
            }
            split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = ne_s - low;
            split_state.nr[is] = nr_s;
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

// Maps the GGUF `<arch>.hidden_activation` string to the FFN op type used by the
// graph builders. Only gated activations that map cleanly to llm_ffn_op_type are
// listed; unrecognized values fall back to GeGLU, which matches the historical
// default for ModernBert-style architectures.
static const std::map<std::string, llm_ffn_op_type> LLM_FFN_OP_TYPES_FROM_STRING = {
    { "gelu",   LLM_FFN_GEGLU  },
    { "geglu",  LLM_FFN_GEGLU  },
    { "silu",   LLM_FFN_SWIGLU },
    { "swish",  LLM_FFN_SWIGLU },
    { "swiglu", LLM_FFN_SWIGLU },
    { "relu",   LLM_FFN_RELU   },
    { "reglu",  LLM_FFN_REGLU  },
};

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback) {
    const auto it = LLM_FFN_OP_TYPES_FROM_STRING.find(name);
    if (it != LLM_FFN_OP_TYPES_FROM_STRING.end()) {
        return it->second;
    }
    return fallback;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        } else {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

struct llama_model::impl {
    std::unique_ptr<llama_stream> stream;
    std::string stream_pattern;
    std::vector<llama_model_tensor_buft_override> stream_overrides;
    impl() = default;
    ~impl() = default;

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    // model memory mapped files
    llama_mmaps mappings;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // HTP REPACK layer chunks share two physical residency slots.
    // Tensor metadata remains permanently bound to one of these slot buffers;
    // chunk contents will be synchronously reloaded before execution.
    struct repack_slot_group {
        ggml_backend_buffer_type_t buft = nullptr;
        size_t slot_size = 0;
        std::vector<ggml_backend_buffer_ptr> slots;

        // Which logical chunk currently occupies each physical slot.
        // Initial model loading intentionally leaves this unknown because
        // several logical chunks overwrite the same slot.
        int32_t resident_chunk[2] = { -1, -1 };
    };

    struct repack_tensor_reload {
        ggml_tensor * tensor = nullptr;

        uint16_t file_idx = 0;
        size_t file_offset = 0;

        // Bytes in the original GGUF representation (Q4_K/Q6_K/etc.).
        // ggml_backend_tensor_set() performs the existing backend repack.
        size_t source_nbytes = 0;
    };

    struct repack_chunk_binding {
        int32_t chunk_id = -1;
        int32_t slot_id  = -1;
        size_t slot_data_offset = 0;
        size_t alloc_size = 0;
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_type_t buft = nullptr;

        std::vector<repack_tensor_reload> tensors;
    };

    // Declared before ctxs_bufs so tensor contexts are destroyed before
    // their shared physical slot buffers.
    std::vector<repack_slot_group> repack_slot_groups;
    std::vector<repack_chunk_binding> repack_chunk_bindings;

    // GGUF files retained after llama_model_loader destruction so evicted
    // logical chunks can be reconstructed into a REPACK slot.
    llama_files repack_files;

    // Async REPACK pipeline.
    //
    // CPU_REPACK keeps Step 1:
    //     Flash/GGUF -> host DRAM runs in background,
    //     set_tensor()/REPACK remains synchronous.
    //
    // HTP REPACK uses experimental Step 2:
    //     Flash/GGUF -> host DRAM -> set_tensor()/REPACK
    //     all run in the background after the destination parity slot has
    //     been released by the previous HTP chunk.
    struct repack_prefetch_result {
        int32_t chunk_id = -1;
        bool ok = false;
        bool backend_set_done = false;
        bool prepacked_load_done = false;
        std::string error;
        size_t source_bytes = 0;
        int64_t read_us = 0;
        int64_t set_tensor_us = 0;
        int64_t total_us = 0;
        std::vector<std::vector<uint8_t>> tensor_data;
    };

    int32_t repack_prefetch_chunk_id = -1;
    std::future<repack_prefetch_result> repack_prefetch_future;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;
};

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    if (params.tensor_split != nullptr) {
        // llama_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

llama_model::~llama_model() {
    fprintf(stderr,
            "LAYER_MADVISE_SUMMARY: model=%p "
            "willneed_calls=%llu willneed_bytes=%llu willneed_failures=%llu willneed_errno=%d "
            "pageout_calls=%llu pageout_bytes=%llu pageout_failures=%llu pageout_errno=%d "
            "cold_calls=%llu cold_bytes=%llu cold_failures=%llu cold_errno=%d "
            "other_calls=%llu other_bytes=%llu other_failures=%llu other_errno=%d "
            "skipped_empty=%llu skipped_non_host=%llu skipped_non_mmap=%llu\n",
            (void *) this,
            (unsigned long long) madvise_calls[0].load(),
            (unsigned long long) madvise_bytes[0].load(),
            (unsigned long long) madvise_failures[0].load(), madvise_last_errno[0].load(),
            (unsigned long long) madvise_calls[1].load(),
            (unsigned long long) madvise_bytes[1].load(),
            (unsigned long long) madvise_failures[1].load(), madvise_last_errno[1].load(),
            (unsigned long long) madvise_calls[2].load(),
            (unsigned long long) madvise_bytes[2].load(),
            (unsigned long long) madvise_failures[2].load(), madvise_last_errno[2].load(),
            (unsigned long long) madvise_calls[3].load(),
            (unsigned long long) madvise_bytes[3].load(),
            (unsigned long long) madvise_failures[3].load(), madvise_last_errno[3].load(),
            (unsigned long long) madvise_skipped_empty.load(),
            (unsigned long long) madvise_skipped_non_host.load(),
            (unsigned long long) madvise_skipped_non_mmap.load());
    for (auto * lora : loras) {
        delete lora;
    }
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    ml.get_key(LLM_KV_EXPERT_USED_COUNT,       hparams.n_expert_used,   false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert      = 0;
            hparams.n_expert_used = 0;
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);
    }

    GGML_ASSERT(hparams.n_expert <= LLAMA_MAX_EXPERTS);
    GGML_ASSERT(hparams.n_expert_used <= hparams.n_expert);
    if (hparams.n_expert > 0) {
        GGML_ASSERT(hparams.n_expert_used > 0);
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(hparams.n_expert_used == 0);
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),    hparams.n_head_arr.end(),    0);
    std::fill(hparams.n_head_kv_arr.begin(), hparams.n_head_kv_arr.end(), 0);
    std::fill(hparams.n_ff_arr.begin(),      hparams.n_ff_arr.end(),      0);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(),    hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(),     hparams.xielu_eps.end(), 0.0f);

    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer(), false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer(), false);

    // Populate deepstack_mapping_arr - initialized to -1 (no deepstack)
    std::fill(hparams.deepstack_mapping_arr.begin(), hparams.deepstack_mapping_arr.end(), -1);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer(), false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR, hparams.rope_attn_factor, false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,       hparams.rope_scaling_alpha, false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // per-arch hparams
    load_arch_hparams(ml);

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const auto & use_mlock    = params.use_mlock;
    const auto & tensor_split = params.tensor_split;

    const int n_layer_all = hparams.n_layer_all;
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (mmap = %s, direct_io = %s)\n",
        __func__, ml.use_mmap ? "true" : "false", ml.use_direct_io ? "true" : "false");

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] /= split_sum;
    }

    const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        const bool is_swa = il < n_layer_all && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
        auto * dev = devices.at(layer_gpu).dev;
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the input layer
    // there is very little benefit to offloading the input layer, so always keep it on the CPU
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };

    // assign the repeating layers to the devices according to the splits
    pimpl->dev_layer.resize(n_layer_all);
    for (int il = 0; il < n_layer_all; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer_all);

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    if (params.stream_weights && !ml.no_alloc) {
        if (!ml.use_mmap || params.n_gpu_layers != 0 || (params.stream_slots < 2 || params.stream_slots > 64)) {
            throw std::runtime_error("ring A requires mmap CPU model and 2..64 slots");
        }
        if (params.stream_chunk < 1 || params.stream_chunk > 256) {
            throw std::runtime_error("ring stream_chunk must be in [1,256]");
        }
        pimpl->stream = std::make_unique<llama_stream>();
        std::string pattern = "blk\\.(";
        for (int i=0;i<n_layer_all;++i) { if(i) pattern += "|"; pattern += std::to_string(i); }
        pattern += ")\\.";
        pimpl->stream_pattern = std::move(pattern);
        if (params.tensor_buft_overrides) {
            for (auto * o=params.tensor_buft_overrides;o->pattern;++o) pimpl->stream_overrides.push_back(*o);
        }
        pimpl->stream_overrides.push_back({pimpl->stream_pattern.c_str(), llama_stream_buffer_type(pimpl->stream.get())});
        pimpl->stream_overrides.push_back({nullptr,nullptr});
        ml.tensor_buft_overrides = pimpl->stream_overrides.data();
        pimpl->has_tensor_overrides = true;
    }

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert      = hparams.n_expert;
        const int64_t n_expert_used = hparams.n_expert_used;

        if (n_expert > 0 && n_expert_used == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(n_layer_all);

        // call the per-model loading function
        load_arch_tensors(ml);

        // generic pass: load optional per-tensor/per-expert ".scale" tensors (e.g. NVFP4 scale2)
        // this avoids having to add scale loading to every architecture
        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            // attention weight scales (per-tensor, shape {1})
            if (!layer.wq_s && layer.wq) {
                layer.wq_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_s && layer.wk) {
                layer.wk_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_s && layer.wv) {
                layer.wv_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_s && layer.wo) {
                layer.wo_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_s && layer.wqkv) {
                layer.wqkv_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_s && layer.wqkv_gate) {
                layer.wqkv_gate_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // dense FFN weight scales (per-tensor, shape {1})
            if (!layer.ffn_gate_s && layer.ffn_gate) {
                layer.ffn_gate_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_s && layer.ffn_down) {
                layer.ffn_down_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_s && layer.ffn_up) {
                layer.ffn_up_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // MoE expert weight scales (per-expert, shape {n_expert})
            if (!layer.ffn_gate_exps_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }

            // recurrent / linear-attention weight scales (per-tensor, shape {1})
            if (!layer.ssm_in_s && layer.ssm_in) {
                layer.ssm_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_s && layer.ssm_out) {
                layer.ssm_out_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_s && layer.ssm_alpha) {
                layer.ssm_alpha_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_s && layer.ssm_beta) {
                layer.ssm_beta_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // input scales
            if (!layer.wq_in_s && layer.wq) {
                layer.wq_in_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_in_s && layer.wk) {
                layer.wk_in_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_in_s && layer.wv) {
                layer.wv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_in_s && layer.wo) {
                layer.wo_in_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_in_s && layer.wqkv) {
                layer.wqkv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_in_s && layer.wqkv_gate) {
                layer.wqkv_gate_in_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_in_s && layer.ffn_gate) {
                layer.ffn_gate_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_in_s && layer.ffn_down) {
                layer.ffn_down_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_in_s && layer.ffn_up) {
                layer.ffn_up_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_exps_in_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_in_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_in_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_in_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_in_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_in_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_in_in_s && layer.ssm_in) {
                layer.ssm_in_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_in_s && layer.ssm_out) {
                layer.ssm_out_in_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_in_s && layer.ssm_alpha) {
                layer.ssm_alpha_in_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_in_s && layer.ssm_beta) {
                layer.ssm_beta_in_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_in_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_in_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
        }
        // output scales
        if (output && output->type == GGML_TYPE_NVFP4) {
            // weight scale
            if (!output_s) {
                output_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "scale"), {1}, TENSOR_NOT_REQUIRED);
            }
            // input scale
            if (!output_in_s) {
                output_in_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "input_scale"), {1}, TENSOR_NOT_REQUIRED);
            }
        }
    }
    ml.done_getting_tensors();

    // Tied NVFP4 output is valid when no separate LM-head scale tensors are present.
    // If sidecar scales exist, the output weight must be an actual output tensor.
    GGML_ASSERT(!(output && tok_embd &&
            strcmp(output->name, tok_embd->name) == 0 &&
            output->type == GGML_TYPE_NVFP4 &&
            (output_s || output_in_s)));
    // populate tensors_by_name
    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    // with layer-chunks, weights are streamed from flash per chunk; pre-faulting the
    // whole file at load (MAP_POPULATE + WILLNEED) would defeat the memory saving,
    // so skip the eager prefetch and let mmap demand-page the weights on access
    const bool prefetch = !params.no_mmap_prefetch;
    ml.init_mappings(prefetch, use_mlock ? &pimpl->mlock_mmaps : nullptr);
    pimpl->mappings.reserve(ml.mappings.size());
    if (pimpl->stream && !setup_layer_stream(ml)) return false;

    // create the backend buffers
    std::vector<std::pair<ggml_context *, llama_buf_map>> ctx_buf_maps;
    ctx_buf_maps.reserve(ml.ctx_map.size());

    // Ensure we have enough capacity for the maximum backend buffer we will potentially create
    const size_t n_max_backend_buffer = ml.ctx_map.size() * ml.files.size();
    pimpl->ctxs_bufs.reserve(n_max_backend_buffer);

    auto is_repack_residency_chunk = [](const llama_model_loader::ctx_key & key) {
        if (key.repack_chunk < 0 || key.buft == nullptr) {
            return false;
        }

        const char * name = ggml_backend_buft_name(key.buft);
        if (name == nullptr) {
            return false;
        }

        // Snapdragon producer path.
        const bool htp_repack =
                strstr(name, "HTP") != nullptr &&
                strstr(name, "REPACK") != nullptr;

        // CPU decode path.
        const bool cpu_repack =
                strcmp(name, "CPU_REPACK") == 0;

        return htp_repack || cpu_repack;
    };

    auto find_repack_slot_group =
            [&](ggml_backend_buffer_type_t buft) -> llama_model::impl::repack_slot_group * {
        for (auto & group : pimpl->repack_slot_groups) {
            if (group.buft == buft) {
                return &group;
            }
        }
        return nullptr;
    };

    // Determine the largest logical REPACK chunk for each buffer type.
    // Default allocates two alternating buffers; opt-in HTP memory mode uses one.
    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        if (!is_repack_residency_chunk(ctx_key)) {
            continue;
        }

        const size_t chunk_size =
                ggml_backend_alloc_ctx_tensors_from_buft_size(
                        ctx_ptr.get(), ctx_key.buft);

        auto * group = find_repack_slot_group(ctx_key.buft);
        if (!group) {
            llama_model::impl::repack_slot_group new_group;
            new_group.buft = ctx_key.buft;
            new_group.slot_size = chunk_size;
            pimpl->repack_slot_groups.emplace_back(std::move(new_group));
        } else {
            group->slot_size = std::max(group->slot_size, chunk_size);
        }
    }

    // Allocate two physical slots by default, or one HTP slot in memory mode.
    for (auto & group : pimpl->repack_slot_groups) {
        const bool single_slot = llama_repack_single_slot_for_buft(group.buft);
        const int slot_count = single_slot ? 1 : 2;
        for (int slot_id = 0; slot_id < slot_count; ++slot_id) {
            ggml_backend_buffer_t raw =
                    ggml_backend_buft_alloc_buffer(group.buft, group.slot_size);

            if (raw == nullptr) {
                throw std::runtime_error(format(
                        "unable to allocate REPACK residency slot %d for %s (%zu bytes)",
                        slot_id,
                        ggml_backend_buft_name(group.buft),
                        group.slot_size));
            }

            ggml_backend_buffer_set_usage(
                    raw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            LLAMA_LOG_INFO(
                    "REPACK_SLOT_ALLOC: buft=%s slot=%d mode=%s slot_count=%d "
                    "requested_bytes=%zu actual_bytes=%zu\n",
                    ggml_backend_buft_name(group.buft),
                    slot_id,
                    single_slot ? "single" : "dual",
                    slot_count,
                    group.slot_size,
                    ggml_backend_buffer_get_size(raw));

            group.slots.emplace_back(raw);
        }
    }

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        llama_buf_map buf_map;
        buf_map.reserve(n_max_backend_buffer);

        // Layer REPACK chunks use fixed physical buffers. Different logical
        // chunks overlap in virtual tensor addresses within the selected slot;
        // runtime residency reloads each chunk before use.
        if (is_repack_residency_chunk(ctx_key)) {
            auto * group = find_repack_slot_group(buft);
            GGML_ASSERT(group != nullptr);
            const bool single_slot = llama_repack_single_slot_for_buft(buft);
            GGML_ASSERT(group->slots.size() == (single_slot ? 1u : 2u));

            const int32_t slot_id = single_slot ? 0 : (ctx_key.repack_chunk & 1);
            ggml_backend_buffer_t slot = group->slots.at(slot_id).get();

            const size_t alignment = ggml_backend_buffer_get_alignment(slot);
            GGML_ASSERT(alignment > 0 && (alignment & (alignment - 1)) == 0);

            char * base = static_cast<char *>(ggml_backend_buffer_get_base(slot));
            size_t offset =
                    (alignment - (reinterpret_cast<uintptr_t>(base) % alignment)) %
                    alignment;

            for (ggml_tensor * t = ggml_get_first_tensor(ctx);
                    t != nullptr;
                    t = ggml_get_next_tensor(ctx, t)) {
                GGML_ASSERT(t->buffer == nullptr);
                GGML_ASSERT(t->data == nullptr);
                GGML_ASSERT(t->view_src == nullptr);

                const size_t alloc_size = GGML_PAD(
                        ggml_backend_buffer_get_alloc_size(slot, t),
                        alignment);

                if (offset + alloc_size > ggml_backend_buffer_get_size(slot)) {
                    throw std::runtime_error(format(
                            "REPACK residency slot overflow: buft=%s chunk=%d tensor=%s "
                            "offset=%zu alloc=%zu slot=%zu",
                            ggml_backend_buft_name(buft),
                            ctx_key.repack_chunk,
                            ggml_get_name(t),
                            offset,
                            alloc_size,
                            ggml_backend_buffer_get_size(slot)));
                }

                const enum ggml_status status =
                        ggml_backend_tensor_alloc(slot, t, base + offset);

                if (status != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error(format(
                            "failed to bind tensor %s to REPACK buffer %s slot %d",
                            ggml_get_name(t),
                            ggml_backend_buft_name(buft),
                            slot_id));
                }

                offset += alloc_size;
            }

            for (uint32_t idx = 0; idx < ml.files.size(); ++idx) {
                buf_map.emplace(idx, slot);
            }

            llama_model::impl::repack_chunk_binding binding;
            binding.chunk_id        = ctx_key.repack_chunk;
            binding.slot_id         = slot_id;
            binding.slot_data_offset =
                    (alignment - (reinterpret_cast<uintptr_t>(base) % alignment)) %
                    alignment;
            binding.alloc_size      = offset;
            binding.ctx             = ctx;
            binding.buft       = buft;

            for (ggml_tensor * t = ggml_get_first_tensor(ctx);
                    t != nullptr;
                    t = ggml_get_next_tensor(ctx, t)) {
                const auto * weight = ml.get_weight(ggml_get_name(t));

                if (weight == nullptr) {
                    continue;
                }

                binding.tensors.push_back({
                        /*.tensor        =*/ t,
                        /*.file_idx      =*/ weight->idx,
                        /*.file_offset   =*/ weight->offs,
                        /*.source_nbytes =*/ ggml_nbytes(t),
                });
            }

            LLAMA_LOG_INFO(
                    "REPACK_CHUNK_DESCRIPTOR: chunk=%d slot=%d tensors=%zu source_ready=1\n",
                    binding.chunk_id,
                    binding.slot_id,
                    binding.tensors.size());

            pimpl->repack_chunk_bindings.emplace_back(std::move(binding));

            LLAMA_LOG_WARN(
                    "REPACK_CHUNK_BIND: buft=%s chunk=%d slot=%d used_bytes=%zu\n",
                    ggml_backend_buft_name(buft),
                    ctx_key.repack_chunk,
                    slot_id,
                    offset);

            // Keep the ggml context alive, but slot ownership lives in
            // repack_slot_groups and must not be duplicated here.
            pimpl->ctxs_bufs.emplace_back(
                    std::move(ctx_ptr),
                    std::vector<ggml_backend_buffer_ptr>{});

            const char * skip_source_env =
                    std::getenv("LLAMA_REPACK_SKIP_SOURCE_PAYLOAD");
            const char * prepack_load_dir =
                    std::getenv("LLAMA_REPACK_PREPACK_LOAD_DIR");
            const char * buft_name = ggml_backend_buft_name(buft);
            const bool htp_repack_source_skip =
                    ml.use_direct_io &&
                    skip_source_env != nullptr &&
                    strcmp(skip_source_env, "1") == 0 &&
                    prepack_load_dir != nullptr &&
                    prepack_load_dir[0] != '\0' &&
                    buft_name != nullptr &&
                    strstr(buft_name, "HTP") != nullptr &&
                    strstr(buft_name, "REPACK") != nullptr;
            if (htp_repack_source_skip) {
                size_t skipped_source_bytes = 0;
                size_t skipped_source_tensors = 0;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx);
                        t != nullptr;
                        t = ggml_get_next_tensor(ctx, t)) {
                    skipped_source_bytes += ggml_nbytes(t);
                    ++skipped_source_tensors;
                }
                LLAMA_LOG_WARN(
                        "REPACK_SOURCE_PAYLOAD_SKIPPED: chunk=%d tensors=%zu source_bytes=%zu mode=metadata_only prepack_dir=%s\n",
                        ctx_key.repack_chunk,
                        skipped_source_tensors,
                        skipped_source_bytes,
                        prepack_load_dir);
            } else {
                ctx_buf_maps.emplace_back(ctx, buf_map);
            }
            continue;
        }

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;
        if (ml.use_mmap && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
            GGML_ASSERT(!ml.no_alloc);
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // only the mmap region containing the tensors in the model is mapped to the backend buffer
                // this is important for metal with apple silicon: if the entire model could be mapped to a metal buffer,
                //     then we could just use metal for all layers
                // this allows using partial offloading when the model size exceeds the metal buffer size, but not the RAM size
                void * addr = nullptr;
                size_t first, last; // NOLINT
                ml.get_mapping_range(&first, &last, &addr, idx, ctx);
                if (first >= last) {
                    continue;
                }
                const size_t max_size = ggml_get_max_tensor_size(ctx);
                ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + first, last - first, max_size);
                if (buf == nullptr) {
                    throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                }
                bufs.emplace_back(buf);
                buf_map.emplace(idx, buf);
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            if (use_mlock && ggml_backend_buffer_is_host(buf)) {
                pimpl->mlock_bufs.emplace_back(new llama_mlock);
                auto & mlock_buf = pimpl->mlock_bufs.back();
                mlock_buf->init   (ggml_backend_buffer_get_base(buf));
                mlock_buf->grow_to(ggml_backend_buffer_get_size(buf));
            }
            bufs.emplace_back(buf);
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                buf_map.emplace(idx, buf);
            }
        }

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_buf_maps.emplace_back(ctx, buf_map);
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_all);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_all + 1;
        const int max_offloadable_layers       = n_layer_all + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    // REPACK_RESIDENCY_DIAG_BEGIN
    // Diagnostic only: report the physical allocation footprint of repacked
    // weight tensors by transformer layer/chunk. This does not change
    // allocation, placement, residency, or execution behavior.
    {
        const int n_layers_diag = (int) hparams.n_layer();

        std::vector<size_t> htp_repack_by_layer(
                std::max(n_layers_diag, 0), 0);
        std::vector<size_t> cpu_repack_by_layer(
                std::max(n_layers_diag, 0), 0);

        size_t htp_repack_tensor_bytes   = 0;
        size_t cpu_repack_tensor_bytes   = 0;
        size_t other_repack_tensor_bytes = 0;

        for (const auto & [name, tensor] : tensors_by_name) {
            if (!tensor || !tensor->buffer) {
                continue;
            }

            ggml_backend_buffer_type_t buft =
                    ggml_backend_buffer_get_type(tensor->buffer);
            if (!buft) {
                continue;
            }

            const char * buft_name_c = ggml_backend_buft_name(buft);
            const std::string buft_name =
                    buft_name_c ? buft_name_c : "";

            if (buft_name.find("REPACK") == std::string::npos) {
                continue;
            }

            size_t bytes =
                    ggml_backend_buft_get_alloc_size(buft, tensor);

            // Match backend allocator alignment as closely as possible.
            const size_t alignment =
                    ggml_backend_buft_get_alignment(buft);
            if (alignment > 1) {
                const size_t rem = bytes % alignment;
                if (rem != 0) {
                    bytes += alignment - rem;
                }
            }

            int layer = -1;
            const auto blk_pos = name.find("blk.");
            if (blk_pos != std::string::npos) {
                layer = atoi(name.c_str() + blk_pos + 4);
            }

            if (buft_name.find("HTP") != std::string::npos) {
                htp_repack_tensor_bytes += bytes;
                if (layer >= 0 && layer < n_layers_diag) {
                    htp_repack_by_layer[layer] += bytes;
                }
            } else if (buft_name.find("CPU") != std::string::npos) {
                cpu_repack_tensor_bytes += bytes;
                if (layer >= 0 && layer < n_layers_diag) {
                    cpu_repack_by_layer[layer] += bytes;
                }
            } else {
                other_repack_tensor_bytes += bytes;
            }
        }

        size_t htp_repack_buffer_bytes = 0;
        size_t cpu_repack_buffer_bytes = 0;
        size_t other_repack_buffer_bytes = 0;

        for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
            GGML_UNUSED(ctx);

            for (const auto & buf : bufs) {
                if (!buf) {
                    continue;
                }

                const char * name_c =
                        ggml_backend_buffer_name(buf.get());
                const std::string name =
                        name_c ? name_c : "";

                if (name.find("REPACK") == std::string::npos) {
                    continue;
                }

                const size_t bytes =
                        ggml_backend_buffer_get_size(buf.get());

                if (name.find("HTP") != std::string::npos) {
                    htp_repack_buffer_bytes += bytes;
                } else if (name.find("CPU") != std::string::npos) {
                    cpu_repack_buffer_bytes += bytes;
                } else {
                    other_repack_buffer_bytes += bytes;
                }
            }
        }

        LLAMA_LOG_INFO(
                "REPACK_TOTAL: "
                "htp_tensor_bytes=%zu htp_buffer_bytes=%zu "
                "cpu_tensor_bytes=%zu cpu_buffer_bytes=%zu "
                "other_tensor_bytes=%zu other_buffer_bytes=%zu\n",
                htp_repack_tensor_bytes,
                htp_repack_buffer_bytes,
                cpu_repack_tensor_bytes,
                cpu_repack_buffer_bytes,
                other_repack_tensor_bytes,
                other_repack_buffer_bytes);

        for (int il = 0; il < n_layers_diag; ++il) {
            LLAMA_LOG_INFO(
                    "REPACK_LAYER_BYTES: "
                    "layer=%d htp_repack_bytes=%zu cpu_repack_bytes=%zu\n",
                    il,
                    htp_repack_by_layer[il],
                    cpu_repack_by_layer[il]);
        }

        // Current experiment uses 36 layers / 9 logical chunks.
        // Diagnostic only; do not alter allocation based on this value yet.
        constexpr int diagnostic_chunks = 9;

        if (n_layers_diag > 0 &&
                n_layers_diag % diagnostic_chunks == 0) {
            const int layers_per_chunk =
                    n_layers_diag / diagnostic_chunks;

            for (int c = 0; c < diagnostic_chunks; ++c) {
                const int begin = c * layers_per_chunk;
                const int end   = begin + layers_per_chunk;

                size_t htp_bytes = 0;
                size_t cpu_bytes = 0;

                for (int il = begin; il < end; ++il) {
                    htp_bytes += htp_repack_by_layer[il];
                    cpu_bytes += cpu_repack_by_layer[il];
                }

                LLAMA_LOG_INFO(
                        "REPACK_CHUNK_BYTES: "
                        "chunk=%d layers=%d-%d "
                        "htp_repack_bytes=%zu cpu_repack_bytes=%zu\n",
                        c,
                        begin,
                        end - 1,
                        htp_bytes,
                        cpu_bytes);
            }
        }
    }
    // REPACK_RESIDENCY_DIAG_END

    if (ml.no_alloc) {
        return true;
    }

    // load tensor data
    for (auto & [ctx, buf_map] : ctx_buf_maps) {
        if (!ml.load_all_data(ctx, buf_map, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }

    if (pimpl->stream) {
        for (const auto & item : tensors_by_name) {
            const auto * w=ml.get_weight(item.first.c_str());
            if (w && pimpl->stream->is_streamed(item.second)) ml.keep_mapped(w->idx,w->offs,ggml_nbytes(item.second));
        }
        pimpl->stream->drop_file_cache();
    }

    // llama_model_loader is destroyed after model load.  Keep the original
    // GGUF file handles only for models that actually use shared REPACK
    // residency so runtime chunk reload remains possible.
    if (!pimpl->repack_chunk_bindings.empty()) {
        if (ml.files.empty()) {
            throw std::runtime_error(
                    "REPACK residency requires persistent GGUF file handles");
        }

        pimpl->repack_files = std::move(ml.files);

        LLAMA_LOG_WARN(
                "REPACK_RELOAD_SOURCE_READY: files=%zu chunks=%zu\n",
                pimpl->repack_files.size(),
                pimpl->repack_chunk_bindings.size());
    }

    if (use_mmap_buffer) {
        for (auto & mapping : ml.mappings) {
            pimpl->mappings.emplace_back(std::move(mapping));
        }
    }

    return true;
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const buft_list_t * buft_list_layer = tn.bid == -1 ? nullptr : pimpl->dev_layer.at(tn.bid).buft_list;

    int32_t repack_chunk_id = -1;

    const int32_t n_layers = (int32_t) hparams.n_layer();
    const int32_t n_chunks = params.layer_chunks;

    if (n_chunks > 0 &&
            n_layers > 0 &&
            n_layers % n_chunks == 0 &&
            tn.bid >= 0 &&
            tn.bid < n_layers) {
        const int32_t layers_per_chunk = n_layers / n_chunks;
        repack_chunk_id = tn.bid / layers_per_chunk;
    }

    return ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        repack_chunk_id, tn, ne, flags);
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : hparams.n_layer_all + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;

    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        // Shared HTP REPACK chunk contexts intentionally own no buffer here.
        // Their physical storage is owned once by repack_slot_groups below.
        if (bufs.empty()) {
            continue;
        }

        if (hparams.no_alloc) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }

    // REPACK logical chunks share a small number of physical residency slots.
    // Count each physical slot exactly once rather than summing the logical
    // per-chunk tensor sizes.
    for (const auto & group : pimpl->repack_slot_groups) {
        for (const auto & slot : group.slots) {
            if (!slot) {
                continue;
            }

            ret[ggml_backend_buffer_get_type(slot.get())] +=
                    ggml_backend_buffer_get_size(slot.get());
        }
    }

    return ret;
}
namespace {
struct llama_backend_memory_visit {
    llama_memory_region_callback callback;
    void * userdata;
    llama_memory_region_kind kind;
};

void llama_backend_memory_visit_cb(void * userdata, void * base, size_t size, ggml_backend_buffer_type_t buft) {
    auto * visit = static_cast<llama_backend_memory_visit *>(userdata);
    visit->callback(visit->userdata, base, size, visit->kind, buft);
}
}

void llama_model::visit_memory_regions(llama_memory_region_callback callback, void * userdata) const {
    if (callback == nullptr) {
        return;
    }

    llama_backend_memory_visit visit{callback, userdata, LLAMA_MEMORY_REGION_MODEL};
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        (void) ctx;
        for (const auto & buf : bufs) {
            ggml_backend_buffer_visit(buf.get(), llama_backend_memory_visit_cb, &visit);
        }
    }
    for (const auto & group : pimpl->repack_slot_groups) {
        for (const auto & slot : group.slots) {
            if (slot) {
                ggml_backend_buffer_visit(slot.get(), llama_backend_memory_visit_cb, &visit);
            }
        }
    }
}

void llama_model_visit_memory_regions(const struct llama_model * model, llama_memory_region_callback callback, void * userdata) {
    if (model != nullptr) {
        model->visit_memory_regions(callback, userdata);
    }
}


uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, hparams.no_alloc);

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        LLAMA_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used         = %u\n",     __func__, hparams.n_expert_used);
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        if (arch == LLM_ARCH_GRANITE &&
            std::any_of(hparams.deepstack_mapping_arr.begin(),
                        hparams.deepstack_mapping_arr.end(),
                        [](const auto & entry) { return entry >= 0; })) {
            LLAMA_LOG_INFO("%s: deepstack_mapping_arr = %s\n", __func__,
                           print_f([&](uint32_t il) { return hparams.deepstack_mapping_arr[il]; },
                           hparams.n_layer_all).c_str());
        }
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                arch == LLM_ARCH_QWEN35 ||
                arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR || arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_MISTRAL4) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MELLUM ||
                arch == LLM_ARCH_COHERE2MOE ||
                arch == LLM_ARCH_QWEN3MOE ||
                arch == LLM_ARCH_OPENAI_MOE ||
                arch == LLM_ARCH_QWEN3VLMOE ||
                arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: n_layer_nextn         = %d\n",     __func__, hparams.n_layer_nextn);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    vocab.print_info();
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

bool llama_model::supports_mmap_weight_offload() const {
    return !pimpl->mappings.empty();
}

bool llama_model::supports_repack_chunk_residency() const {
    const bool ok =
            !pimpl->repack_chunk_bindings.empty() &&
            !pimpl->repack_slot_groups.empty() &&
            !pimpl->repack_files.empty();

    static std::atomic<int> diag_count { 0 };
    if (diag_count.fetch_add(1) < 12) {
        LLAMA_LOG_WARN(
                "REPACK_SUPPORT_DIAG: model=%p bindings=%zu slot_groups=%zu files=%zu result=%d\n",
                (const void *) this,
                pimpl->repack_chunk_bindings.size(),
                pimpl->repack_slot_groups.size(),
                pimpl->repack_files.size(),
                ok ? 1 : 0);
    }

    return ok;
}

bool llama_model::repack_single_slot_mode() const {
    if (!llama_repack_single_slot_requested() ||
            pimpl->repack_chunk_bindings.empty()) {
        return false;
    }
    for (const auto & binding : pimpl->repack_chunk_bindings) {
        if (!llama_repack_single_slot_for_buft(binding.buft)) {
            return false;
        }
    }
    return true;
}

bool llama_model::repack_async_backend_set_enabled() const {
    if (repack_single_slot_mode()) {
        return false;
    }
    const bool supports = supports_repack_chunk_residency();

    static std::atomic<int> diag_count { 0 };
    const bool diag = diag_count.fetch_add(1) < 12;

    if (!supports) {
        if (diag) {
            LLAMA_LOG_WARN(
                    "REPACK_ASYNC_ELIG: model=%p supports=0 bindings=%zu result=0\n",
                    (const void *) this,
                    pimpl->repack_chunk_bindings.size());
        }
        return false;
    }

    const char * cpu_async_env = getenv("LLAMA_REPACK_ASYNC_CPU");
    const bool allow_cpu_async =
            cpu_async_env != nullptr &&
            atoi(cpu_async_env) == 1;

    bool saw_repack_binding = false;

    for (const auto & binding : pimpl->repack_chunk_bindings) {
        const char * buft_name =
                binding.buft != nullptr
                    ? ggml_backend_buft_name(binding.buft)
                    : nullptr;

        if (diag) {
            LLAMA_LOG_WARN(
                    "REPACK_ASYNC_ELIG_BIND: model=%p chunk=%d slot=%d buft=%s allow_cpu=%d\n",
                    (const void *) this,
                    binding.chunk_id,
                    binding.slot_id,
                    buft_name ? buft_name : "null",
                    allow_cpu_async ? 1 : 0);
        }

        if (buft_name == nullptr ||
                strstr(buft_name, "REPACK") == nullptr) {
            if (diag) {
                LLAMA_LOG_WARN(
                        "REPACK_ASYNC_ELIG_END: model=%p result=0 reason=non_repack\n",
                        (const void *) this);
            }
            return false;
        }

        const bool is_htp =
                strstr(buft_name, "HTP") != nullptr;

        const bool is_cpu =
                strcmp(buft_name, "CPU_REPACK") == 0;

        if (is_htp || (is_cpu && allow_cpu_async)) {
            saw_repack_binding = true;
            continue;
        }

        if (diag) {
            LLAMA_LOG_WARN(
                    "REPACK_ASYNC_ELIG_END: model=%p result=0 buft=%s\n",
                    (const void *) this,
                    buft_name);
        }
        return false;
    }

    if (diag) {
        LLAMA_LOG_WARN(
                "REPACK_ASYNC_ELIG_END: model=%p result=%d\n",
                (const void *) this,
                saw_repack_binding ? 1 : 0);
    }

    return saw_repack_binding;
}

bool llama_model::repack_prefetch_chunk_async(int32_t chunk_id) const {
    if (repack_single_slot_mode()) {
        LLAMA_LOG_INFO(
                "REPACK_ASYNC_PREFETCH_DISABLED: chunk=%d reason=single_slot_mode\n",
                chunk_id);
        return false;
    }
    if (!supports_repack_chunk_residency()) {
        return false;
    }

    // There must be at most one outstanding residency operation per model.
    // repack_load_chunk() consumes it before the next chunk becomes active.
    if (pimpl->repack_prefetch_future.valid()) {
        LLAMA_LOG_ERROR(
                "REPACK_ASYNC_PREFETCH_FAIL: chunk=%d "
                "reason=prefetch_already_pending pending_chunk=%d\n",
                chunk_id,
                pimpl->repack_prefetch_chunk_id);
        return false;
    }

    llama_model::impl::repack_chunk_binding * binding = nullptr;

    for (auto & cur : pimpl->repack_chunk_bindings) {
        if (cur.chunk_id == chunk_id) {
            binding = &cur;
            break;
        }
    }

    if (binding == nullptr) {
        LLAMA_LOG_ERROR(
                "REPACK_ASYNC_PREFETCH_FAIL: chunk=%d reason=binding_not_found\n",
                chunk_id);
        return false;
    }

    const bool async_backend_set = repack_async_backend_set_enabled();
    const char * buft_name =
            binding->buft != nullptr
                ? ggml_backend_buft_name(binding->buft)
                : "unknown";

    llama_model::impl::repack_slot_group * group = nullptr;
    for (auto & cur : pimpl->repack_slot_groups) {
        if (cur.buft == binding->buft) {
            group = &cur;
            break;
        }
    }

    if (group == nullptr ||
            binding->slot_id < 0 ||
            binding->slot_id >= (int32_t) group->slots.size()) {
        LLAMA_LOG_ERROR(
                "REPACK_ASYNC_PREFETCH_FAIL: chunk=%d reason=slot_not_found\n",
                chunk_id);
        return false;
    }

    ggml_backend_buffer_t slot =
            group->slots.at(binding->slot_id).get();

    pimpl->repack_prefetch_chunk_id = chunk_id;

    try {
        pimpl->repack_prefetch_future = std::async(
                std::launch::async,
                [this, binding, chunk_id, async_backend_set, slot]()
                        -> llama_model::impl::repack_prefetch_result {
                    llama_paging_observation observation("async_group_read", chunk_id, chunk_id);
                    llama_model::impl::repack_prefetch_result result;
                    result.chunk_id = chunk_id;

                    const int64_t total_t0 = ggml_time_us();

                    try {
                        // Offline-REPACK POC load path.
                        //
                        // A prepacked chunk contains the final physical HTP slot
                        // image, excluding only the slot-base alignment prefix.
                        // Restore it directly into the idle residency slot and
                        // completely bypass per-tensor backend set_tensor/REPACK.
                        const char * prepack_load_dir =
                                std::getenv("LLAMA_REPACK_PREPACK_LOAD_DIR");

                        if (prepack_load_dir != nullptr &&
                                prepack_load_dir[0] != '\0' &&
                                binding->buft != nullptr &&
                                strstr(ggml_backend_buft_name(binding->buft), "HTP") != nullptr &&
                                strstr(ggml_backend_buft_name(binding->buft), "REPACK") != nullptr) {
                            const size_t load_offset = binding->slot_data_offset;

                            if (binding->alloc_size < load_offset) {
                                result.error = "prepacked_bad_range";
                                result.total_us = ggml_time_us() - total_t0;
                                return result;
                            }

                            const size_t load_size =
                                    binding->alloc_size - load_offset;

                            const std::string path = format(
                                    "%s/chunk-%d.bin",
                                    prepack_load_dir,
                                    chunk_id);

                            FILE * fp = std::fopen(path.c_str(), "rb");

                            if (fp != nullptr) {
                                if (std::fseek(fp, 0, SEEK_END) != 0) {
                                    std::fclose(fp);
                                    result.error = "prepacked_seek_end_failed";
                                    result.total_us = ggml_time_us() - total_t0;
                                    return result;
                                }

                                const long file_size = std::ftell(fp);

                                if (file_size < 0 ||
                                        (size_t) file_size != load_size ||
                                        std::fseek(fp, 0, SEEK_SET) != 0) {
                                    std::fclose(fp);
                                    result.error = "prepacked_size_mismatch";
                                    result.total_us = ggml_time_us() - total_t0;
                                    return result;
                                }

                                char * slot_base = static_cast<char *>(
                                        ggml_backend_buffer_get_base(slot));

                                if (slot_base == nullptr) {
                                    std::fclose(fp);
                                    result.error = "prepacked_null_slot_base";
                                    result.total_us = ggml_time_us() - total_t0;
                                    return result;
                                }

                                const int64_t read_t0 = ggml_time_us();

                                const size_t nread = std::fread(
                                        slot_base + load_offset,
                                        1,
                                        load_size,
                                        fp);

                                const int close_rc = std::fclose(fp);

                                result.read_us =
                                        ggml_time_us() - read_t0;

                                if (nread != load_size || close_rc != 0) {
                                    result.error = "prepacked_read_failed";
                                    result.total_us = ggml_time_us() - total_t0;
                                    return result;
                                }

                                result.source_bytes = load_size;
                                result.set_tensor_us = 0;
                                result.backend_set_done = false;
                                result.prepacked_load_done = true;
                                result.total_us =
                                        ggml_time_us() - total_t0;
                                result.ok = true;

                                LLAMA_LOG_WARN(
                                        "REPACK_PREPACK_LOAD: chunk=%d slot=%d "
                                        "offset=%zu bytes=%zu read_ms=%.3f path=%s\n",
                                        chunk_id,
                                        binding->slot_id,
                                        load_offset,
                                        load_size,
                                        result.read_us / 1000.0,
                                        path.c_str());

                                return result;
                            }

                            LLAMA_LOG_WARN(
                                    "REPACK_PREPACK_LOAD_MISS: chunk=%d path=%s "
                                    "fallback=runtime_repack\n",
                                    chunk_id,
                                    path.c_str());
                        }

                        result.tensor_data.reserve(binding->tensors.size());

                        const int64_t read_t0 = ggml_time_us();

                        // Stage the complete logical GGUF chunk in host DRAM.
                        for (const auto & desc : binding->tensors) {
                            if (desc.tensor == nullptr ||
                                    desc.file_idx >= pimpl->repack_files.size()) {
                                result.error = "bad_descriptor";
                                result.total_us = ggml_time_us() - total_t0;
                                return result;
                            }

                            result.tensor_data.emplace_back(desc.source_nbytes);
                            auto & buf = result.tensor_data.back();

                            llama_file * file =
                                    pimpl->repack_files.at(desc.file_idx).get();

                            file->seek(desc.file_offset, SEEK_SET);
                            file->read_raw(buf.data(), desc.source_nbytes);

                            result.source_bytes += desc.source_nbytes;
                        }

                        result.read_us = ggml_time_us() - read_t0;

                        // Step 2 is enabled only for HTP REPACK.  The caller
                        // schedules this operation only after the destination
                        // parity slot has been released by the preceding HTP
                        // chunk, so this writes the idle slot while the other
                        // slot is being consumed by HTP compute.
                        if (async_backend_set) {
                            const int64_t set_t0 = ggml_time_us();

                            for (size_t i = 0;
                                    i < binding->tensors.size();
                                    ++i) {
                                const auto & desc = binding->tensors[i];
                                const auto & buf  = result.tensor_data[i];

                                if (buf.size() != desc.source_nbytes) {
                                    result.error =
                                            "async_staged_size_mismatch";
                                    result.set_tensor_us =
                                            ggml_time_us() - set_t0;
                                    result.total_us =
                                            ggml_time_us() - total_t0;
                                    return result;
                                }

                                // Q4_K -> Q4_1 tiled and the other existing
                                // backend-specific REPACK transformations are
                                // performed inside the buffer set_tensor path.
                                ggml_backend_tensor_set(
                                        desc.tensor,
                                        buf.data(),
                                        0,
                                        desc.source_nbytes);
                            }

                            result.set_tensor_us =
                                    ggml_time_us() - set_t0;
                            result.backend_set_done = true;
                        }

                        result.total_us = ggml_time_us() - total_t0;
                        result.ok = true;
                    } catch (const std::exception & e) {
                        result.total_us = ggml_time_us() - total_t0;
                        result.error = e.what();
                    }

                    return result;
                });

        LLAMA_LOG_WARN(
                "REPACK_ASYNC_PREFETCH: buft=%s chunk=%d "
                "action=scheduled backend_set=%d\n",
                buft_name,
                chunk_id,
                async_backend_set ? 1 : 0);

        return true;
    } catch (const std::exception & e) {
        pimpl->repack_prefetch_chunk_id = -1;

        LLAMA_LOG_ERROR(
                "REPACK_ASYNC_PREFETCH_FAIL: buft=%s chunk=%d reason=%s\n",
                buft_name,
                chunk_id,
                e.what());

        return false;
    }
}

bool llama_model::repack_load_chunk(int32_t chunk_id) const {
    if (!supports_repack_chunk_residency()) {
        return false;
    }
    llama_paging_observation observation("repack_group_load", chunk_id, chunk_id);

    llama_model::impl::repack_chunk_binding * binding = nullptr;

    for (auto & cur : pimpl->repack_chunk_bindings) {
        if (cur.chunk_id == chunk_id) {
            binding = &cur;
            break;
        }
    }

    if (binding == nullptr) {
        LLAMA_LOG_ERROR(
                "REPACK_CHUNK_LOAD_FAIL: chunk=%d reason=binding_not_found\n",
                chunk_id);
        return false;
    }

    llama_model::impl::repack_slot_group * group = nullptr;

    for (auto & cur : pimpl->repack_slot_groups) {
        if (cur.buft == binding->buft) {
            group = &cur;
            break;
        }
    }

    if (group == nullptr ||
            binding->slot_id < 0 ||
            binding->slot_id >= (int32_t) group->slots.size()) {
        LLAMA_LOG_ERROR(
                "REPACK_CHUNK_LOAD_FAIL: chunk=%d reason=slot_not_found\n",
                chunk_id);
        return false;
    }

    const int32_t slot_id = binding->slot_id;
    const char * buft_name =
            binding->buft != nullptr
                ? ggml_backend_buft_name(binding->buft)
                : "unknown";

    if (slot_id < 2 && group->resident_chunk[slot_id] == chunk_id) {
        LLAMA_LOG_INFO(
                "REPACK_CHUNK_LOAD: buft=%s chunk=%d slot=%d action=hit\n",
                buft_name,
                chunk_id,
                slot_id);
        return true;
    }

    ggml_backend_buffer_t slot = group->slots.at(slot_id).get();

    llama_model::impl::repack_prefetch_result prefetched;
    bool staged = false;
    int64_t prefetch_wait_us = 0;

    if (pimpl->repack_prefetch_future.valid()) {
        if (pimpl->repack_prefetch_chunk_id != chunk_id) {
            LLAMA_LOG_ERROR(
                    "REPACK_CHUNK_LOAD_FAIL: buft=%s chunk=%d "
                    "reason=prefetch_chunk_mismatch pending_chunk=%d\n",
                    buft_name,
                    chunk_id,
                    pimpl->repack_prefetch_chunk_id);
            return false;
        }

        const int64_t wait_t0 = ggml_time_us();
        prefetched = pimpl->repack_prefetch_future.get();
        prefetch_wait_us = ggml_time_us() - wait_t0;
        pimpl->repack_prefetch_chunk_id = -1;

        if (!prefetched.ok) {
            LLAMA_LOG_ERROR(
                    "REPACK_CHUNK_LOAD_FAIL: buft=%s chunk=%d "
                    "reason=async_pipeline_failed error=%s\n",
                    buft_name,
                    chunk_id,
                    prefetched.error.c_str());
            return false;
        }

        if (prefetched.chunk_id != chunk_id ||
                (!prefetched.prepacked_load_done &&
                 prefetched.tensor_data.size() != binding->tensors.size())) {
            LLAMA_LOG_ERROR(
                    "REPACK_CHUNK_LOAD_FAIL: buft=%s chunk=%d "
                    "reason=bad_prefetch_result\n",
                    buft_name,
                    chunk_id);
            return false;
        }

        staged = true;
    }

    // Offline-REPACK POC synchronous load path.
    //
    // chunk 0/1 normally arrive here without an async prefetch future.
    // Restore their final physical HTP slot images directly from the
    // prepacked sidecars, then reuse the common staged-result path below.
    if (!staged) {
        const char * prepack_load_dir =
                std::getenv("LLAMA_REPACK_PREPACK_LOAD_DIR");

        if (prepack_load_dir != nullptr &&
                prepack_load_dir[0] != '\0' &&
                binding->buft != nullptr &&
                strstr(ggml_backend_buft_name(binding->buft), "HTP") != nullptr &&
                strstr(ggml_backend_buft_name(binding->buft), "REPACK") != nullptr) {
            const size_t load_offset = binding->slot_data_offset;

            if (binding->alloc_size < load_offset) {
                LLAMA_LOG_ERROR(
                        "REPACK_PREPACK_SYNC_LOAD_FAIL: chunk=%d "
                        "reason=bad_range\n",
                        chunk_id);
                return false;
            }

            const size_t load_size =
                    binding->alloc_size - load_offset;

            const std::string path = format(
                    "%s/chunk-%d.bin",
                    prepack_load_dir,
                    chunk_id);

            FILE * fp = std::fopen(path.c_str(), "rb");

            if (fp != nullptr) {
                if (std::fseek(fp, 0, SEEK_END) != 0) {
                    std::fclose(fp);
                    LLAMA_LOG_ERROR(
                            "REPACK_PREPACK_SYNC_LOAD_FAIL: chunk=%d "
                            "reason=seek_end_failed path=%s\n",
                            chunk_id,
                            path.c_str());
                    return false;
                }

                const long file_size = std::ftell(fp);

                if (file_size < 0 ||
                        (size_t) file_size != load_size ||
                        std::fseek(fp, 0, SEEK_SET) != 0) {
                    std::fclose(fp);
                    LLAMA_LOG_ERROR(
                            "REPACK_PREPACK_SYNC_LOAD_FAIL: chunk=%d "
                            "reason=size_mismatch expected=%zu actual=%ld "
                            "path=%s\n",
                            chunk_id,
                            load_size,
                            file_size,
                            path.c_str());
                    return false;
                }

                char * slot_base = static_cast<char *>(
                        ggml_backend_buffer_get_base(slot));

                if (slot_base == nullptr) {
                    std::fclose(fp);
                    LLAMA_LOG_ERROR(
                            "REPACK_PREPACK_SYNC_LOAD_FAIL: chunk=%d "
                            "reason=null_slot_base\n",
                            chunk_id);
                    return false;
                }

                const int64_t read_t0 = ggml_time_us();

                const size_t nread = std::fread(
                        slot_base + load_offset,
                        1,
                        load_size,
                        fp);

                const int64_t read_us = ggml_time_us() - read_t0;

#if defined(POSIX_FADV_DONTNEED)
                const char * cache_drop_env =
                        std::getenv("LLAMA_REPACK_PREPACK_CACHE_DROP");
                if (nread == load_size && repack_single_slot_mode() &&
                        cache_drop_env != nullptr &&
                        std::strcmp(cache_drop_env, "1") == 0) {
                    // Computation uses the copied slot, not the file cache.
                    const int advice_rc = posix_fadvise(
                            fileno(fp), 0, 0, POSIX_FADV_DONTNEED);
                    LLAMA_LOG_WARN(
                            "REPACK_PREPACK_CACHE_ADVICE: chunk=%d slot=%d "
                            "advice=dontneed requested_bytes=%zu rc=%d "
                            "completion=advised path=%s\n",
                            chunk_id, slot_id, load_size, advice_rc,
                            path.c_str());
                }
#endif

                const int close_rc = std::fclose(fp);

                if (nread != load_size || close_rc != 0) {
                    LLAMA_LOG_ERROR(
                            "REPACK_PREPACK_SYNC_LOAD_FAIL: chunk=%d "
                            "reason=read_failed read=%zu expected=%zu "
                            "path=%s\n",
                            chunk_id,
                            nread,
                            load_size,
                            path.c_str());
                    return false;
                }

                prefetched.chunk_id = chunk_id;
                prefetched.ok = true;
                prefetched.backend_set_done = false;
                prefetched.prepacked_load_done = true;
                prefetched.source_bytes = load_size;
                prefetched.read_us = read_us;
                prefetched.set_tensor_us = 0;
                prefetched.total_us = read_us;

                staged = true;

                LLAMA_LOG_WARN(
                        "REPACK_PREPACK_SYNC_LOAD: chunk=%d slot=%d "
                        "offset=%zu bytes=%zu read_ms=%.3f path=%s\n",
                        chunk_id,
                        slot_id,
                        load_offset,
                        load_size,
                        read_us / 1000.0,
                        path.c_str());
            } else {
                LLAMA_LOG_WARN(
                        "REPACK_PREPACK_SYNC_LOAD_MISS: chunk=%d path=%s "
                        "fallback=runtime_repack\n",
                        chunk_id,
                        path.c_str());
            }
        }
    }

    std::vector<uint8_t> read_buf;
    size_t source_bytes = 0;
    int64_t sync_read_us = 0;
    int64_t set_tensor_us = 0;

    // This is scheduler-side latency after any future wait.  For Step 2 the
    // expensive set_tensor/REPACK work has already happened on the worker.
    const int64_t t0 = ggml_time_us();

    if (staged &&
            (prefetched.backend_set_done ||
             prefetched.prepacked_load_done)) {
        source_bytes  = prefetched.source_bytes;
        set_tensor_us = prefetched.set_tensor_us;
    } else {
        try {
            for (size_t i = 0; i < binding->tensors.size(); ++i) {
                const auto & desc = binding->tensors[i];

                if (desc.tensor == nullptr ||
                        desc.file_idx >= pimpl->repack_files.size()) {
                    LLAMA_LOG_ERROR(
                            "REPACK_CHUNK_LOAD_FAIL: buft=%s chunk=%d "
                            "reason=bad_descriptor\n",
                            buft_name,
                            chunk_id);
                    return false;
                }

                if (desc.tensor->buffer != slot) {
                    LLAMA_LOG_ERROR(
                            "REPACK_CHUNK_LOAD_FAIL: buft=%s chunk=%d "
                            "tensor=%s reason=slot_binding_mismatch\n",
                            buft_name,
                            chunk_id,
                            ggml_get_name(desc.tensor));
                    return false;
                }

                const void * source = nullptr;

                if (staged) {
                    const auto & buf = prefetched.tensor_data[i];

                    if (buf.size() != desc.source_nbytes) {
                        LLAMA_LOG_ERROR(
                                "REPACK_CHUNK_LOAD_FAIL: buft=%s chunk=%d "
                                "tensor=%s reason=staged_size_mismatch\n",
                                buft_name,
                                chunk_id,
                                ggml_get_name(desc.tensor));
                        return false;
                    }

                    source = buf.data();
                } else {
                    read_buf.resize(desc.source_nbytes);

                    llama_file * file =
                            pimpl->repack_files.at(desc.file_idx).get();

                    const int64_t read_t0 = ggml_time_us();
                    file->seek(desc.file_offset, SEEK_SET);
                    file->read_raw(read_buf.data(), desc.source_nbytes);
                    sync_read_us += ggml_time_us() - read_t0;

                    source = read_buf.data();
                }

                const int64_t set_t0 = ggml_time_us();

                ggml_backend_tensor_set(
                        desc.tensor,
                        source,
                        0,
                        desc.source_nbytes);

                set_tensor_us += ggml_time_us() - set_t0;
                source_bytes += desc.source_nbytes;
            }
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR(
                    "REPACK_CHUNK_LOAD_FAIL: buft=%s chunk=%d "
                    "slot=%d error=%s\n",
                    buft_name,
                    chunk_id,
                    slot_id,
                    e.what());
            return false;
        }
    }

    // Optional offline-REPACK POC:
    // After the normal backend set_tensor/REPACK path has completely
    // materialized this logical chunk, dump the final physical HTP slot bytes.
    //
    // The dump excludes the slot-base alignment prefix.  On a later process
    // invocation the same physical image can therefore be restored at that
    // invocation's own slot_data_offset even if the slot virtual address differs.
    const char * prepack_dump_dir =
            std::getenv("LLAMA_REPACK_PREPACK_DUMP_DIR");

    if (prepack_dump_dir != nullptr &&
            prepack_dump_dir[0] != '\0' &&
            binding->buft != nullptr &&
            strstr(buft_name, "HTP") != nullptr &&
            strstr(buft_name, "REPACK") != nullptr) {
        const size_t dump_offset = binding->slot_data_offset;

        if (binding->alloc_size < dump_offset) {
            LLAMA_LOG_ERROR(
                    "REPACK_PREPACK_DUMP_FAIL: chunk=%d "
                    "reason=bad_range offset=%zu alloc=%zu\n",
                    chunk_id,
                    dump_offset,
                    binding->alloc_size);
            return false;
        }

        const size_t dump_size = binding->alloc_size - dump_offset;

        const std::string final_path = format(
                "%s/chunk-%d.bin",
                prepack_dump_dir,
                chunk_id);

        // Each logical chunk is dumped only once.  Later graph passes reuse
        // the existing sidecar instead of repeatedly writing it.
        if (access(final_path.c_str(), F_OK) != 0) {
            const std::string tmp_path = final_path + ".tmp";

            char * slot_base = static_cast<char *>(
                    ggml_backend_buffer_get_base(slot));

            if (slot_base == nullptr) {
                LLAMA_LOG_ERROR(
                        "REPACK_PREPACK_DUMP_FAIL: chunk=%d reason=null_slot_base\n",
                        chunk_id);
                return false;
            }

            const int64_t dump_t0 = ggml_time_us();

            FILE * fp = std::fopen(tmp_path.c_str(), "wb");
            if (fp == nullptr) {
                LLAMA_LOG_ERROR(
                        "REPACK_PREPACK_DUMP_FAIL: chunk=%d path=%s "
                        "reason=fopen\n",
                        chunk_id,
                        tmp_path.c_str());
                return false;
            }

            const size_t written = std::fwrite(
                    slot_base + dump_offset,
                    1,
                    dump_size,
                    fp);

            const int close_rc = std::fclose(fp);

            if (written != dump_size || close_rc != 0) {
                std::remove(tmp_path.c_str());

                LLAMA_LOG_ERROR(
                        "REPACK_PREPACK_DUMP_FAIL: chunk=%d "
                        "written=%zu expected=%zu close_rc=%d\n",
                        chunk_id,
                        written,
                        dump_size,
                        close_rc);
                return false;
            }

            if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                std::remove(tmp_path.c_str());

                LLAMA_LOG_ERROR(
                        "REPACK_PREPACK_DUMP_FAIL: chunk=%d path=%s "
                        "reason=rename\n",
                        chunk_id,
                        final_path.c_str());
                return false;
            }

            const int64_t dump_us = ggml_time_us() - dump_t0;

            LLAMA_LOG_WARN(
                    "REPACK_PREPACK_DUMP: chunk=%d slot=%d "
                    "offset=%zu bytes=%zu elapsed_ms=%.3f path=%s\n",
                    chunk_id,
                    slot_id,
                    dump_offset,
                    dump_size,
                    dump_us / 1000.0,
                    final_path.c_str());
        }
    }

    // Only the scheduler/main thread publishes residency.  The worker may
    // write the idle physical slot, but it never changes residency metadata.
    if (slot_id < 2) {
        group->resident_chunk[slot_id] = chunk_id;
    }

    const int64_t elapsed_us = ggml_time_us() - t0;

    LLAMA_LOG_WARN(
            "REPACK_CHUNK_LOAD: buft=%s chunk=%d slot=%d tensors=%zu "
            "source_bytes=%zu staged=%d async_backend_set=%d "
            "prefetch_read_ms=%.3f boundary_wait_ms=%.3f "
            "sync_read_ms=%.3f set_tensor_ms=%.3f "
            "async_set_tensor_ms=%.3f async_total_ms=%.3f "
            "elapsed_ms=%.3f action=reload\n",
            buft_name,
            chunk_id,
            slot_id,
            binding->tensors.size(),
            source_bytes,
            staged ? 1 : 0,
            staged && prefetched.backend_set_done ? 1 : 0,
            staged ? prefetched.read_us / 1000.0 : 0.0,
            prefetch_wait_us / 1000.0,
            sync_read_us / 1000.0,
            set_tensor_us / 1000.0,
            staged && prefetched.backend_set_done
                    ? prefetched.set_tensor_us / 1000.0
                    : 0.0,
            staged ? prefetched.total_us / 1000.0 : 0.0,
            elapsed_us / 1000.0);

    return true;
}

// ===== Layer-by-layer weight offloading via madvise =====

namespace {

enum class llama_weight_madvise_result {
    SUCCESS,
    FAILED,
    SKIP_EMPTY,
    SKIP_NON_HOST,
    SKIP_NON_MMAP,
};

static llama_weight_madvise_result llama_madvise_mmap_tensor(
        const llama_mmaps & mappings,
        const ggml_tensor * tensor,
        int advice,
        size_t & advised_bytes,
        int & error_code) {
    advised_bytes = 0;
    error_code = 0;

    if (!tensor || !tensor->data) {
        return llama_weight_madvise_result::SKIP_EMPTY;
    }

    const size_t tensor_size = ggml_nbytes(tensor);
    if (tensor_size == 0) {
        return llama_weight_madvise_result::SKIP_EMPTY;
    }

    // Layer-chunk paging is strictly a CPU/host mmap optimization.
    // Never issue host madvise() against HTP/NPU/device buffers.
    if (!tensor->buffer ||
            !ggml_backend_buffer_is_host(tensor->buffer)) {
        return llama_weight_madvise_result::SKIP_NON_HOST;
    }

    const uintptr_t tensor_start =
            reinterpret_cast<uintptr_t>(tensor->data);

    bool inside_model_mmap = false;

    for (const auto & mapping : mappings) {
        if (!mapping || !mapping->addr() || mapping->size() == 0) {
            continue;
        }

        const uintptr_t map_start =
                reinterpret_cast<uintptr_t>(mapping->addr());
        const size_t map_size = mapping->size();

        if (tensor_start < map_start) {
            continue;
        }

        const uintptr_t offset = tensor_start - map_start;

        // Avoid pointer/size overflow and require the complete tensor
        // payload to belong to this model-file mmap.
        if (offset <= map_size &&
                tensor_size <= map_size - offset) {
            inside_model_mmap = true;
            break;
        }
    }

    if (!inside_model_mmap) {
        return llama_weight_madvise_result::SKIP_NON_MMAP;
    }

    long page_size_long = sysconf(_SC_PAGESIZE);
    if (page_size_long <= 0) {
        page_size_long = 4096;
    }

    const uintptr_t page_size =
            static_cast<uintptr_t>(page_size_long);

    const uintptr_t advise_start =
            tensor_start - tensor_start % page_size;

    const size_t prefix =
            static_cast<size_t>(tensor_start - advise_start);

    if (tensor_size > SIZE_MAX - prefix) {
        error_code = EOVERFLOW;
        return llama_weight_madvise_result::FAILED;
    }

    const size_t advise_size = tensor_size + prefix;

    errno = 0;
    const int ret = madvise(
            reinterpret_cast<void *>(advise_start),
            advise_size,
            advice);

    advised_bytes = advise_size;

    if (ret != 0) {
        error_code = errno;
        return llama_weight_madvise_result::FAILED;
    }

    return llama_weight_madvise_result::SUCCESS;
}

} // namespace

static int llama_weight_madvise_stats_index(int advice) {
    if (advice == MADV_WILLNEED) return 0;
    if (advice == MADV_PAGEOUT) return 1;
    if (advice == MADV_COLD) return 2;
    return 3;
}

void llama_model::madvise_all_weights(int advice) const {
    size_t total_bytes = 0;

    int successes = 0;
    int failures = 0;
    int skipped_empty = 0;
    int skipped_non_host = 0;
    int skipped_non_mmap = 0;
    int last_errno = 0;

    for (const auto & [name, tensor] : tensors_by_name) {
        if (name.find("cache") != std::string::npos) {
            continue;
        }

        size_t advised_bytes = 0;
        int error_code = 0;

        switch (llama_madvise_mmap_tensor(
                pimpl->mappings,
                tensor,
                advice,
                advised_bytes,
                error_code)) {
            case llama_weight_madvise_result::SUCCESS:
                ++successes;
                total_bytes += advised_bytes;
                break;

            case llama_weight_madvise_result::FAILED:
                ++failures;
                total_bytes += advised_bytes;
                last_errno = error_code;
                break;

            case llama_weight_madvise_result::SKIP_EMPTY:
                ++skipped_empty;
                break;

            case llama_weight_madvise_result::SKIP_NON_HOST:
                ++skipped_non_host;
                break;

            case llama_weight_madvise_result::SKIP_NON_MMAP:
                ++skipped_non_mmap;
                break;
        }
    }

    const int stats_index = llama_weight_madvise_stats_index(advice);
    madvise_calls[stats_index].fetch_add(successes + failures);
    madvise_bytes[stats_index].fetch_add(total_bytes);
    madvise_failures[stats_index].fetch_add(failures);
    if (last_errno != 0) madvise_last_errno[stats_index].store(last_errno);
    madvise_skipped_empty.fetch_add(skipped_empty);
    madvise_skipped_non_host.fetch_add(skipped_non_host);
    madvise_skipped_non_mmap.fetch_add(skipped_non_mmap);
}

void llama_model::madvise_layer_weights(
        int il_start,
        int il_end,
        int advice) const {
    madvise_layer_weights(il_start, il_end, advice, {});
}

void llama_model::madvise_layer_weights(
        int il_start,
        int il_end,
        int advice,
        const std::vector<bool> & layer_skip) const {
    llama_paging_observation observation("madvise_layer_range", il_start, il_end, advice);
    size_t total_bytes = 0;

    int successes = 0;
    int failures = 0;
    int skipped_empty = 0;
    int skipped_non_host = 0;
    int skipped_non_mmap = 0;
    int last_errno = 0;

    for (const auto & [name, tensor] : tensors_by_name) {
        if (name.find("cache") != std::string::npos) {
            continue;
        }

        const auto blk_pos = name.find("blk.");
        if (blk_pos == std::string::npos) {
            continue;
        }

        const int layer = atoi(name.c_str() + blk_pos + 4);
        if (layer < il_start || layer >= il_end) {
            continue;
        }

        // ConfLayer exclusion/protection mask:
        // true means this layer must not be touched by this madvise operation.
        if (layer < (int) layer_skip.size() && layer_skip[layer]) {
            continue;
        }

        size_t advised_bytes = 0;
        int error_code = 0;

        switch (llama_madvise_mmap_tensor(
                pimpl->mappings,
                tensor,
                advice,
                advised_bytes,
                error_code)) {
            case llama_weight_madvise_result::SUCCESS:
                ++successes;
                total_bytes += advised_bytes;
                break;

            case llama_weight_madvise_result::FAILED:
                ++failures;
                total_bytes += advised_bytes;
                last_errno = error_code;
                break;

            case llama_weight_madvise_result::SKIP_EMPTY:
                ++skipped_empty;
                break;

            case llama_weight_madvise_result::SKIP_NON_HOST:
                ++skipped_non_host;
                break;

            case llama_weight_madvise_result::SKIP_NON_MMAP:
                ++skipped_non_mmap;
                break;
        }
    }

    const int stats_index = llama_weight_madvise_stats_index(advice);
    madvise_calls[stats_index].fetch_add(successes + failures);
    madvise_bytes[stats_index].fetch_add(total_bytes);
    madvise_failures[stats_index].fetch_add(failures);
    if (last_errno != 0) madvise_last_errno[stats_index].store(last_errno);
    madvise_skipped_empty.fetch_add(skipped_empty);
    madvise_skipped_non_host.fetch_add(skipped_non_host);
    madvise_skipped_non_mmap.fetch_add(skipped_non_mmap);
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    llama_memory_i * res;

    switch (arch) {
        // Models that need specific instantiation should be handled in the
        // switch statement
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
            {
                res = nullptr;
            } break;
        case LLM_ARCH_DEEPSEEK32:
            {
                res = new llama_kv_cache_dsa(
                        *this,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        1,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        nullptr);
            } break;
        // Models that need standard caching should rely on recurrent/hybrid
        // checks
        default:
            {
                // The MTP head is dense-attention only on hybrid Qwen3.5/3.6, so use a plain
                // attention KV cache for the MTP context instead of the hybrid wrapper.
                const bool mtp_on_hybrid_qwen35 =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE);

                if (llm_arch_is_recurrent(arch)) {
                    res = new llama_memory_recurrent(
                            *this,
                            GGML_TYPE_F32,
                            GGML_TYPE_F32,
                            cparams.offload_kqv,
                            std::max((uint32_t) 1, cparams.n_seq_max),
                            cparams.n_seq_max,
                            cparams.n_rs_seq,
                            nullptr);
                } else if (llm_arch_is_hybrid(arch) && !mtp_on_hybrid_qwen35) {
                    // The main difference between hybrid architectures is the
                    // layer filters, so pick the right one here
                    llama_memory_hybrid::layer_filter_cb filter_attn = nullptr;
                    llama_memory_hybrid::layer_filter_cb filter_recr = nullptr;
                    if (arch == LLM_ARCH_FALCON_H1) {
                        filter_attn = [&](uint32_t) { return true; };
                        filter_recr = [&](uint32_t) { return true; };
                    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
                        filter_attn = [&](uint32_t il) {
                            return !hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                        filter_recr = [&](uint32_t il) {
                            return hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                    } else if (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE) {
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il);
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il);
                        };
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        // Use hybrid-iswa for hybrid models with SWA
                        res = new llama_memory_hybrid_iswa(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_swa_full     */ params.swa_full,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_ubatch     */ cparams.n_ubatch,
                            /* attn_n_pad        */ 1,
                            /* recurrent_type_r  */ GGML_TYPE_F32,
                            /* recurrent_type_s  */ GGML_TYPE_F32,
                            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr));
                    } else {
                        res = new llama_memory_hybrid(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_pad        */ 1,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ GGML_TYPE_F32,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr));
                    }
                } else {
                    llama_kv_cache::layer_filter_cb filter = nullptr;
                    llama_memory_i::layer_reuse_cb reuse = nullptr;
                    llama_kv_cache::layer_share_cb share = nullptr;

                    if (arch == LLM_ARCH_GEMMA3N || arch == LLM_ARCH_GEMMA4) {
                        reuse = [&](uint32_t il) {
                            GGML_ASSERT(hparams.n_layer_kv_from_start >= 2);

                            if (il >= (uint32_t)hparams.n_layer_kv_from_start) {
                                return hparams.n_layer_kv_from_start - (hparams.is_swa(il) ? 2 : 1);
                            }

                            return -1;
                        };
                    }

                    if (mtp_on_hybrid_qwen35) {
                        filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    }

                    if ((arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_HY_V3) && hparams.n_layer_nextn > 0) {
                        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                        } else {
                            filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
                        }
                    }

                    if (arch == LLM_ARCH_DEEPSEEK4) {
                        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                        res = new llama_kv_cache_dsv4(
                                *this,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                params.swa_full,
                                cparams.kv_unified,
                                cparams.n_ctx_seq,
                                cparams.n_seq_max,
                                cparams.n_ubatch,
                                1,
                                filter,
                                reuse);
                    } else if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        GGML_ASSERT(hparams.is_swa_any());

                        if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                            llama_memory_t mem_other = llama_get_memory(cparams.ctx_other);

                            share = [&](int32_t il) {
                                const llama_model * model_other = llama_get_model(cparams.ctx_other);

                                if (hparams.is_swa(il)) {
                                    return llama_model_n_layer(model_other) - 2;
                                }

                                return llama_model_n_layer(model_other) - 1;
                            };

                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    1,
                                    mem_other,
                                    filter,
                                    reuse,
                                    share);
                        } else {
                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    1,
                                    nullptr,
                                    filter,
                                    reuse,
                                    share);
                        }
                    } else {
                        GGML_ASSERT(!hparams.is_swa_any());

                        if (cparams.cluster_attn) {
                            // Use cluster-enabled KV cache with offloading
                            res = new llama_kv_cache_cluster(
                                    *this,
                                    hparams,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    1,
                                    hparams.n_swa,
                                    hparams.swa_type,
                                    nullptr,
                                    filter,
                                    nullptr,
                                    nullptr,
                                    cparams);
                        } else {
                            res = new llama_kv_cache(
                                    *this,
                                    hparams,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    1,
                                    hparams.n_swa,
                                    hparams.swa_type,
                                    nullptr,
                                    filter,
                                    nullptr,
                                    nullptr);
                        }
                    }
                }
            }
    }

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    // add on pooling layer
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    // add backend sampling layers (if any)
    llm->build_sampling();

    // if the gguf model was converted with --sentence-transformers-dense-modules
    // there will be two additional dense projection layers
    // dense linear projections are applied after pooling
    // TODO: move reranking logic here and generalize
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    llm->res->set_outputs(params);

    return llm->res->get_gf();
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.use_mmap                    =*/ true,
        /*.use_direct_io               =*/ false,
        /*.use_mlock                   =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.stream_weights              =*/ false,
        /*.stream_slots                =*/ 2,
        /*.stream_io                   =*/ LLAMA_STREAM_IO_DIRECT,
        /*.stream_chunk                =*/ 1,
        /*.no_mmap_prefetch            =*/ false,
        /*.layer_chunks                =*/ 0,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_free_model(llama_model * model) {
    llama_model_free(model);
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_n_swa(const llama_model * model) {
    // dsv4 kv-cache has SWA but it cannot be used as a rollback because of
    // other compression ratios, so we return 0 here
    if (model->arch == LLM_ARCH_DEEPSEEK4) {
        return 0;
    }
    return model->hparams.n_swa;
}


uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

// deprecated
int32_t llama_n_ctx_train(const llama_model * model) {
    return llama_model_n_ctx_train(model);
}

// deprecated
int32_t llama_n_embd(const llama_model * model) {
    return llama_model_n_embd(model);
}

// deprecated
int32_t llama_n_layer(const llama_model * model) {
    return llama_model_n_layer(model);
}

// deprecated
int32_t llama_n_head(const llama_model * model) {
    return llama_model_n_head(model);
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_KIMI_LINEAR:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_GLM_DSA:
            return LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_DFLASH:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:    return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL) {}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;
    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

llama_stream * llama_model::get_stream() const { return pimpl->stream.get(); }

bool llama_model_base::setup_layer_stream(llama_model_loader & ml) {
    auto * stream = get_stream();
    auto * buft = llama_stream_buffer_type(stream);
    for (const auto & file : ml.files) if (stream->add_file(file->path(),file->size()) < 0) return false;
    for (const auto & entry : ml.ctx_map) {
        if (entry.first.buft != buft) continue;
        for (auto * t=ggml_get_first_tensor(entry.second.get());t;t=ggml_get_next_tensor(entry.second.get(),t)) {
            const auto * w=ml.get_weight(ggml_get_name(t));
            if (!w || !stream->add_tensor(w->idx,w->offs,ggml_nbytes(t),ggml_get_name(t),t)) return false;
        }
    }
    std::vector<char *> bases;
    for (const auto & mapping : ml.mappings) bases.push_back((char *)mapping->addr());
    return stream->finalize(hparams.n_layer(),params.stream_slots,params.stream_io,bases,params.stream_chunk);
}

enum llama_stream_engine llama_stream_engine_default(void) {
    const char * e=getenv("LLAMA_STREAM_ENGINE");
    if (!e || strcmp(e,"madvise")==0) return LLAMA_STREAM_ENGINE_MADVISE;
    if (strcmp(e,"ring")==0) return LLAMA_STREAM_ENGINE_RING;
    throw std::invalid_argument("LLAMA_STREAM_ENGINE must be madvise or ring");
}
