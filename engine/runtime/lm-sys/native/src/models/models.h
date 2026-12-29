#pragma once

#include "lm-model.h"
#include "lm-graph.h"
#include "lm-model-loader.h"

// note: almost all graphs require at least sqrtf, so include cmath globally
#include <cmath>
#include <map>

class lm_memory_hybrid_idx_context;

static inline anet_tensor * build_gdn_l2_norm(anet_context * ctx, anet_tensor * x, float eps) {
    const float n = x->ne[0];

    return anet_scale(ctx, anet_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n));
}

//
// base classes
//

struct llm_build_mamba_base : public llm_graph_context {
    llm_build_mamba_base(const llm_graph_params & params);

    virtual ~llm_build_mamba_base() = default;

    anet_tensor * build_mamba_layer(llm_graph_input_rs * inp, anet_tensor * cur, const lm_ubatch & ubatch, int il);
    anet_tensor * build_mamba2_layer(llm_graph_input_rs * inp, anet_tensor * cur, const lm_ubatch & ubatch, int il) const;

};

struct llm_build_delta_net_base : public llm_graph_context {
    llm_build_delta_net_base(const llm_graph_params & params);

    virtual ~llm_build_delta_net_base() = default;

    // returns pair of output and new state
    std::pair<anet_tensor *, anet_tensor *> build_delta_net(
                anet_tensor * q,
                anet_tensor * k,
                anet_tensor * v,
                anet_tensor * g,
                anet_tensor * b,
                anet_tensor * s);

    // read conv state from cache, concat with qkv_mixed, write back (single slot or per-token)
    // qkv_mixed: (qkv_dim, n_seq_tokens, n_seqs); returns conv_input: (kernel_size + n_seq_tokens - 1, channels, n_seqs)
    anet_tensor * build_conv_state(
            llm_graph_input_rs * inp,
            anet_tensor *        conv_states_all,
            anet_tensor *        qkv_mixed,
            int64_t              conv_kernel_size,
            int64_t              conv_channels,
            int                  il);

    anet_tensor * build_kda_conv1d(
            llm_graph_input_rs * inp,
            anet_tensor *        conv_states_all,
            anet_tensor *        conv_states_seq,
            int64_t              qkv,
            anet_tensor *        x_proj,
            anet_tensor *        conv_w,
            int64_t              d_conv,
            int64_t              head_dim,
            int64_t              n_heads,
            int64_t              n_seq_tokens,
            int64_t              n_seqs,
            int                  il);

    // run delta-net attention and write the new recurrent state(s) back to ssm_states_all
    // s: (head_v_dim, head_v_dim, num_v_heads, n_seqs); returns output: (head_v_dim, num_v_heads, n_seq_tokens, n_seqs)
    anet_tensor * build_recurrent_attn(
            llm_graph_input_rs * inp,
            anet_tensor *        ssm_states_all,
            anet_tensor *        q,
            anet_tensor *        k,
            anet_tensor *        v,
            anet_tensor *        g,
            anet_tensor *        b,
            anet_tensor *        s,
            int                  il);

    // rs_replay variants: replay the kept pending tokens, then keep or commit the new ones [TAG_RECURRENT_REPLAY]
    // x: [channels, n_seq_tokens, n_seqs] new conv inputs; returns [n_conv + n_seq_tokens, channels, n_seqs]
    // a row of conv_states_all can hold several histories [channels, n_conv + n_pend] one after the other (KDA: q, k, v):
    // blk picks one, and hist_rows are the rows of the ubatch cells (build_rs) shared by the blocks, nullptr gathers them
    anet_tensor * build_conv_state_replay(
            llm_graph_input_rs * inp,
            anet_tensor *        conv_states_all,
            anet_tensor *        x,
            int64_t              n_conv,
            int64_t              channels,
            int                  il,
            anet_tensor *        hist_rows = nullptr,
            int64_t              blk       = 0);

    anet_tensor * build_recurrent_attn_replay(
            llm_graph_input_rs * inp,
            anet_tensor *        ssm_states_all,
            anet_tensor *        q,
            anet_tensor *        k,
            anet_tensor *        v,
            anet_tensor *        g,
            anet_tensor *        b,
            anet_tensor *        s,
            int                  il);
};

struct llm_build_lfm_base : public llm_graph_context {
    llm_build_lfm_base(const llm_graph_params & params);

    virtual ~llm_build_lfm_base() = default;

    anet_tensor * build_lfm_shortconv(const lm_memory_recurrent_context * mctx_recr,
                                      llm_graph_input_rs * inp_recr,
                                      anet_tensor * cur,
                                      int il);

    // no recurrent state (decision graphs): causal over the ubatch from a zero state
    anet_tensor * build_lfm_shortconv(anet_tensor * cur,
                                      int il);

    anet_tensor * build_lfm_dense_ffn(anet_tensor * cur,
                                      int il);

    anet_tensor * build_lfm_moe_ffn(anet_tensor * cur,
                                    int il);
};

struct llm_build_rwkv6_base : public llm_graph_context {
    llm_build_rwkv6_base(const llm_graph_params & params);

    virtual ~llm_build_rwkv6_base() = default;

    anet_tensor * build_rwkv6_channel_mix(const lm_layer * layer,
                                          anet_tensor *       cur,
                                          anet_tensor *       x_prev,
                                          llm_arch            arch) const;

    anet_tensor * build_rwkv6_time_mix(llm_graph_input_rs * inp,
                                       anet_tensor *        cur,
                                       anet_tensor *        x_prev,
                                       const lm_ubatch & ubatch,
                                       int                  il) const;
};

// Base class for RWKV7-related models
struct llm_build_rwkv7_base : public llm_graph_context {
    llm_build_rwkv7_base(const llm_graph_params & params);

    virtual ~llm_build_rwkv7_base() = default;

    // RWKV7-specific graph building methods
    anet_tensor * build_rwkv7_channel_mix(const lm_layer * layer,
                                          anet_tensor *       cur,
                                          anet_tensor *       x_prev,
                                          llm_arch            arch) const;
    anet_tensor * build_rwkv7_time_mix(llm_graph_input_rs * inp,
                                       anet_tensor *        cur,
                                       anet_tensor *        x_prev,
                                       anet_tensor *&       first_layer_value,
                                       const lm_ubatch & ubatch,
                                       int                  il) const;
};

//
// models
//

struct lm_model_llama : public lm_model_base {
    lm_model_llama(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool embed>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_llama4 : public lm_model_base {
    lm_model_llama4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_llama_embed : public lm_model_llama {
    lm_model_llama_embed(const struct lm_model_params & params) : lm_model_llama(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_llama

    template <bool embed>
    using graph = lm_model_llama::graph<embed>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_maincoder : public lm_model_base {
    lm_model_maincoder(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_maion_coder : public lm_model_base {
    lm_model_maion_coder(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_talkie : public lm_model_base {
    lm_model_talkie(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_deci : public lm_model_base {
    lm_model_deci(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_baichuan : public lm_model_base {
    lm_model_baichuan(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_falcon : public lm_model_base {
    lm_model_falcon(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_grok : public lm_model_base {
    lm_model_grok(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_starcoder : public lm_model_base {
    lm_model_starcoder(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_refact : public lm_model_base {
    lm_model_refact(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_bert : public lm_model_base {
    lm_model_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_jina_bert_v2 : public lm_model_base {
    lm_model_jina_bert_v2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_jina_bert_v3 : public lm_model_base {
    lm_model_jina_bert_v3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nomic_bert : public lm_model_base {
    lm_model_nomic_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nomic_bert_moe : public lm_model_base {
    lm_model_nomic_bert_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_modern_bert : public lm_model_base {
    lm_model_modern_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        anet_tensor * build_decision_head(
                anet_tensor * inp,
                llm_graph_input_attn_no_cache * inp_attn,
                anet_tensor * inp_out_ids);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_neo_bert : public lm_model_base {
    lm_model_neo_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_eurobert : public lm_model_base {
    lm_model_eurobert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_bloom : public lm_model_base {
    lm_model_bloom(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Quant-only stub for mmproj GGUFs
// none of these are ever called, they only exist to satisfy the lm_model_base interface
struct lm_model_clip : public lm_model_base {
    lm_model_clip(const struct lm_model_params & params) : lm_model_base(params) {}

    [[noreturn]]
    void load_arch_hparams(lm_model_loader & ml) override;

    [[noreturn]]
    void load_arch_tensors(lm_model_loader & ml) override;

    [[noreturn]]
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mpt : public lm_model_base {
    lm_model_mpt(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_stablelm : public lm_model_base {
    lm_model_stablelm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mellum : public lm_model_base {
    lm_model_mellum(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    template <bool iswa>
    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nanbeige : public lm_model_base {
    lm_model_nanbeige(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    int  n_loops = 1;
    int  n_layer_phys = 0;
    bool skip_loop_final_norm = false;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen : public lm_model_base {
    lm_model_qwen(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen2 : public lm_model_base {
    lm_model_qwen2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_dream : public lm_model_base {
    lm_model_dream(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_llada : public lm_model_base {
    lm_model_llada(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_llada_moe : public lm_model_base {
    lm_model_llada_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_rnd1 : public lm_model_base {
    lm_model_rnd1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen2vl : public lm_model_base {
    lm_model_qwen2vl(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen2moe : public lm_model_base {
    lm_model_qwen2moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_sensenova_u1 : public lm_model_base {
    lm_model_sensenova_u1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    float rope_freq_base_spatial = 10000.0f;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen3 : public lm_model_base {
    lm_model_qwen3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    protected:
        // the helpers alone, a derived graph builds its own body
        struct no_build {};
        graph(const llm_graph_params & params, no_build) : llm_graph_context(params) {}

        // the layers and the final norm: [n_embd, n_outputs]
        anet_tensor * build_backbone();
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_aion : public lm_model_qwen3 {
    lm_model_aion(const lm_model_params & params) : lm_model_qwen3(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
};

// Qwen3 with the decision head of vllm-sr Decision 2.0: one score per option
struct lm_model_decision2 : public lm_model_qwen3 {
    lm_model_decision2(const struct lm_model_params & params) : lm_model_qwen3(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    anet_tensor * option_norm     = nullptr;
    anet_tensor * option_norm_b   = nullptr;
    anet_tensor * query_norm      = nullptr;
    anet_tensor * query_norm_b    = nullptr;
    anet_tensor * key             = nullptr;
    anet_tensor * query           = nullptr;
    anet_tensor * option_mlp      = nullptr;
    anet_tensor * option_mlp_b    = nullptr;
    anet_tensor * query_mlp       = nullptr;
    anet_tensor * scorer_out      = nullptr;

    class input_decision;

    struct graph : public lm_model_qwen3::graph {
        graph(const llm_graph_params & params);
    private:
        // hidden: [n_embd, n_outputs], returns one score per option: [1, n_options]
        anet_tensor * build_head(anet_tensor * hidden, input_decision * inp);

        const lm_model_decision2 & model;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen3moe : public lm_model_base {
    lm_model_qwen3moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_flint : public lm_model_base {
    lm_model_flint(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen3vl : public lm_model_base {
    lm_model_qwen3vl(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen3vlmoe : public lm_model_base {
    lm_model_qwen3vlmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen3tts : public lm_model_qwen3vl {
    lm_model_qwen3tts(const struct lm_model_params & params) : lm_model_qwen3vl(params) {}
};

struct lm_model_phi2 : public lm_model_base {
    lm_model_phi2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_phi3 : public lm_model_base {
    lm_model_phi3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_phimoe : public lm_model_base {
    lm_model_phimoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    using graph = lm_model_phi3::graph<iswa>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_plamo : public lm_model_base {
    lm_model_plamo(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_plamo2 : public lm_model_base {
    lm_model_plamo2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
        private:
            anet_tensor * build_plamo2_mamba_layer(llm_graph_input_rs * inp, anet_tensor * cur, const lm_ubatch & ubatch, int il);
            anet_tensor * build_plamo2_attn_layer(llm_graph_input_attn_kv * inp, anet_tensor * inp_pos, anet_tensor * cur,
                                                    int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_plamo3 : public lm_model_base {
    lm_model_plamo3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gpt2 : public lm_model_base {
    lm_model_gpt2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_pockettts : public lm_model_base {
    lm_model_pockettts(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_moshi : public lm_model_base {
    lm_model_moshi(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_kokoro : public lm_model_base {
    lm_model_kokoro(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    // token + position embeddings are narrower than n_embd, then projected up
    anet_tensor * tok_embd_proj   = nullptr;
    anet_tensor * tok_embd_proj_b = nullptr;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_tiny_voca : public lm_model_base {
    lm_model_tiny_voca(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_zonos3 : public lm_model_base {
    lm_model_zonos3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const lm_memory_params &, const lm_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        // Full AttnRes bank: embedding + every sublayer output so far, [n_embd, n_src, n_tokens]
        anet_tensor * bank = nullptr;

        void          attn_res_push(anet_tensor * cur);
        anet_tensor * attn_res_route(anet_tensor * query, int il);

        anet_tensor * build_layer_attn(llm_graph_input_attn_kv * inp, anet_tensor * cur, anet_tensor * inp_pos, int il);
        anet_tensor * build_layer_gdn(llm_graph_input_rs * inp, anet_tensor * cur, int il);
        anet_tensor * build_layer_ffn(anet_tensor * cur, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_codeshell : public lm_model_base {
    lm_model_codeshell(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_orion : public lm_model_base {
    lm_model_orion(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_internlm2 : public lm_model_base {
    lm_model_internlm2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_minicpm3 : public lm_model_base {
    lm_model_minicpm3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma : public lm_model_base {
    lm_model_gemma(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma2 : public lm_model_base {
    lm_model_gemma2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma3 : public lm_model_base {
    lm_model_gemma3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma3n : public lm_model_base {
    lm_model_gemma3n(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        const int64_t n_embd_head;
        const int64_t n_embd_altup;
        const int64_t n_altup;
        const int     i_altup_act;
        const int     n_layer_sparsity = 10; // number of layers using activation sparsity
        const float   f_sparsity_std_mul = 1.6448533535003662f; // std_multiplier = normal_dist.icdf(0.95)

        graph(const llm_graph_params & params);
        anet_tensor * calc_magnitude(anet_tensor * x);

        // TODO: refactor in common "per-layer" functionality [TAG_PER_LAYER]
        anet_tensor * build_inp_per_layer();
        anet_tensor * project_per_layer_inputs(anet_tensor * inp_batch, anet_tensor * inp_per_layer);

        anet_tensor * gaussian_topk(anet_tensor * x);
        anet_tensor * altup_compute_router_modalities(anet_tensor * x, int il);
        anet_tensor * altup_predict(anet_tensor * cur, int il);
        anet_tensor * laurel(anet_tensor * cur, int il);
        anet_tensor * altup_correct(anet_tensor * predictions, anet_tensor * activated, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma4 : public lm_model_base {
    lm_model_gemma4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        const int64_t n_embd_per_layer;

        graph(const llm_graph_params & params);

        // TODO: refactor in common "per-layer" functionality [TAG_PER_LAYER]
        anet_tensor * build_inp_per_layer();
        anet_tensor * project_per_layer_inputs(anet_tensor * inp_batch, anet_tensor * inp_per_layer);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma4_assistant : public lm_model_base {
    lm_model_gemma4_assistant(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma_embedding : public lm_model_base {
    lm_model_gemma_embedding(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gemma_embedding2 : public lm_model_base {
    lm_model_gemma_embedding2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        anet_tensor * build_inp_per_layer(anet_tensor * inpL);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_starcoder2 : public lm_model_base {
    lm_model_starcoder2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mamba : public lm_model_base {
    lm_model_mamba(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mamba2 : public lm_model_base {
    lm_model_mamba2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_mamba::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_maple : public lm_model_base {
    lm_model_maple(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_jamba : public lm_model_base {
    lm_model_jamba(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_xverse : public lm_model_base {
    lm_model_xverse(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_command_r : public lm_model_base {
    lm_model_command_r(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_cohere2 : public lm_model_base {
    lm_model_cohere2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_cohere2moe : public lm_model_base {
    lm_model_cohere2moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_dbrx : public lm_model_base {
    lm_model_dbrx(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_olmo : public lm_model_base {
    lm_model_olmo(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_olmo2 : public lm_model_base {
    lm_model_olmo2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    float get_yarn_attn_factor(const lm_cparams & cparams) const override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_olmoe : public lm_model_base {
    lm_model_olmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_muse_spark : public lm_model_base {
    lm_model_muse_spark(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_muse_glimmer : public lm_model_base {
    lm_model_muse_glimmer(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_openelm : public lm_model_base {
    lm_model_openelm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_gptneox : public lm_model_base {
    lm_model_gptneox(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_arctic : public lm_model_base {
    lm_model_arctic(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_deepseek : public lm_model_base {
    lm_model_deepseek(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_deepseek2 : public lm_model_base {
    lm_model_deepseek2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    float get_yarn_attn_factor(const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_deepseek32 : public lm_model_base {
    lm_model_deepseek32(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_dots3note : public lm_model_base {
    lm_model_dots3note(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// YaRN attention factor that cancels anet's rope mscale (the DeepSeek-V4 reference applies none)
static inline float dsv4_rope_attn_factor(float freq_scale, float ext_factor) {
    if (ext_factor == 0.0f) {
        return 1.0f;
    }

    return 1.0f / (1.0f + 0.1f*logf(1.0f/freq_scale));
}

struct lm_model_deepseek4 : public lm_model_base {
    lm_model_deepseek4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    bool lid_k_hdmd() const override { return true; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        struct no_build {};
        graph(const llm_graph_params & params, no_build) : llm_graph_context(params) {}
        graph(const llm_graph_params & params);

        // collapse the hc streams with per-stream weights
        anet_tensor * build_hc_pre(
                anet_tensor * x,
                anet_tensor * weights,
                int il) const;

        // mean over the hyper-connection streams: [n_embd, hc, n_tokens] -> [n_embd, n_tokens]
        anet_tensor * build_hc_mean(anet_tensor * x) const;

        // all outputs of the hc mix builders:
        //   build_hc_pre   - cur is the collapsed input, post / comb feed build_hc_post
        //   build_hc_mixes - pre is the pre weights, post / comb feed build_hc_post
        struct hc_pre {
            anet_tensor * cur;
            anet_tensor * post;
            anet_tensor * comb;
        };

        struct hc_mixes {
            anet_tensor * pre;
            anet_tensor * post;
            anet_tensor * comb;
        };

        hc_pre build_hc_pre(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base,
                int il) const;

        hc_mixes build_hc_mixes(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base,
                int il) const;

        anet_tensor * build_hc_post(
                anet_tensor * x,
                anet_tensor * residual,
                anet_tensor * post,
                anet_tensor * comb,
                int il) const;

        anet_tensor * build_hc_sinkhorn(
                anet_tensor * comb,
                int il) const;

        anet_tensor * build_hc_head(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base) const;

        anet_tensor * build_attention(
                llm_graph_input_dsv4 * inp_dsv4,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                int il) const;

        anet_tensor * build_attention(
                llm_graph_input_attn_k_iswa * inp_mtp,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                int il) const;

        anet_tensor * build_attention_impl(
                llm_graph_input_dsv4 * inp_dsv4,
                llm_graph_input_attn_k_iswa * inp_mtp,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                int il) const;

        anet_tensor * build_hca_compressed_kv_from_state(
                anet_tensor * kv_state,
                anet_tensor * score_state,
                anet_tensor * state_read_idxs,
                anet_tensor * comp_pos,
                anet_tensor * norm,
                int64_t n_embd_head,
                const char * name,
                int il) const;

        anet_tensor * build_overlap_compressed_kv_from_state(
                anet_tensor * kv_state,
                anet_tensor * score_state,
                anet_tensor * state_read_idxs,
                anet_tensor * comp_pos,
                anet_tensor * norm,
                int64_t ratio,
                int64_t n_embd_head,
                const char * name,
                int il) const;

        anet_tensor * build_lid_top_k(
                llm_graph_input_dsv4 * inp_dsv4,
                anet_tensor * qr,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                int il) const;

        anet_tensor * build_top_k_mask(
                anet_tensor * kq_mask,
                anet_tensor * top_k,
                const char * name,
                int il) const;

        anet_tensor * build_csa_lid_attention(
                llm_graph_input_dsv4 * inp_dsv4,
                llm_graph_input_dsv4_raw * inp_attn,
                anet_tensor * q,
                anet_tensor * kv,
                anet_tensor * qr,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                anet_tensor * sinks,
                float kq_scale,
                int il) const;

        anet_tensor * build_hca_attention(
                llm_graph_input_dsv4 * inp_dsv4,
                llm_graph_input_dsv4_raw * inp_attn,
                anet_tensor * q,
                anet_tensor * kv,
                anet_tensor * sinks,
                float kq_scale,
                int il) const;

        anet_tensor * build_raw_attention(
                llm_graph_input_dsv4_raw * inp_attn,
                anet_tensor * q,
                anet_tensor * kv,
                anet_tensor * sinks,
                float kq_scale,
                int il) const;

    };

    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_xing4_0 : public lm_model_base {
    lm_model_xing4_0(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);

        anet_tensor * build_hc_pre(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base,
                anet_tensor ** post,
                anet_tensor ** comb,
                int il) const;

        anet_tensor * build_hc_pre(
                anet_tensor * x,
                anet_tensor * weights,
                int il) const;

        anet_tensor * build_hc_sinkhorn(
                anet_tensor * comb,
                int il) const;

        anet_tensor * build_hc_post(
                anet_tensor * x,
                anet_tensor * residual,
                anet_tensor * post,
                anet_tensor * comb,
                int il) const;
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_deepseek41 : public lm_model_deepseek4 {
    lm_model_deepseek41(const struct lm_model_params & params) : lm_model_deepseek4(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    bool lid_k_hdmd() const override { return false; }

    // Engram: the hash constants are hparams.ple_* (one module per Engram layer), hashed on the host (anet has no int64 mul/xor/mod)
    int engram_index(int il) const;

    void engram_hash(int e, const lm_ubatch & ubatch, const std::vector<lm_token> & prev, std::vector<int32_t> & out) const;

    struct graph : public lm_model_deepseek4::graph {
        graph(const llm_graph_params & params);
        // helpers only (no graph built): base of graph_dsv41
        graph(const llm_graph_params & params, no_build) : lm_model_deepseek4::graph(params, no_build{}) {}

        anet_tensor * build_engram(
                const lm_model_deepseek41 & model,
                anet_tensor * x,
                anet_tensor * rows,
                anet_tensor * keep,
                int il) const;

        anet_tensor * build_attention41(
                const lm_model_deepseek41 & model,
                llm_graph_input_dsv4 * inp_dsv4,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                anet_tensor * cand_pin,
                int il);

        std::vector<anet_tensor *> topk_of; // top-k of each index source layer
        std::vector<anet_tensor *> comp_row_of; // [n_layer] new compressed rows of each kv source (for mirrors)
        anet_tensor * cand_sel    = nullptr; // candidate blocks of the candidate source layer
        int64_t       cand_n_comp = 0;       // compressed rows the candidate source scored

        // sparse path (LM_DSV41_SPARSE=0 disables): fused indexer, FA bounded to window + top-k, decode gather
        bool sparse = true;
        // gather path, shared by layers with the same top-k: selected K rows per (storage layer, top-k source),
        // the sorted top-k and the mask per top-k source (one input copy per split)
        std::map<std::pair<int32_t, int32_t>, anet_tensor *> gather_k_of;
        std::map<int32_t, anet_tensor *> gather_sel_of;
        std::map<int32_t, anet_tensor *> gather_mask_of;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_deepseek2ocr : public lm_model_base {
    lm_model_deepseek2ocr(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_deepseek2::graph;

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_glm_dsa : public lm_model_base {
    lm_model_glm_dsa(const struct lm_model_params & params) : lm_model_base(params) {}

    uint32_t loop_start = 0;
    uint32_t loop_end   = 0;
    uint32_t n_phys     = 0;
    anet_tensor * loop_gate[2]   = {};
    anet_tensor * loop_gate_b[2] = {};

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params_indexer(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_eagle3 : public lm_model_base {
    lm_model_eagle3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        anet_tensor * build_inp_embd_enc() const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_dflash : public lm_model_base {
    lm_model_dflash(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override;
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    enum variant_type {
        VARIANT_DFLASH,
        VARIANT_DFLASH2,
        VARIANT_DSPARK,
        VARIANT_LILICORR,
    };

    enum backbone_type {
        BACKBONE_BASE,
        BACKBONE_DSV4,
        BACKBONE_DSV41,
        BACKBONE_MISTRAL_LARGE4,
    };

    variant_type  variant  = VARIANT_DFLASH;
    backbone_type backbone = BACKBONE_BASE;

    void load_hparams_lilicorr(lm_model_loader & ml);
    void load_hparams_dsv4(lm_model_loader & ml);
    void load_hparams_mistral_large4(lm_model_loader & ml);
    void load_tensors_dflash2();
    void load_tensors_dflash2_conv();
    void load_tensors_dspark(int64_t n_vocab_draft);
    void load_tensors_lilicorr();
    void load_tensors_layers_base();
    void load_tensors_layers_dsv4();
    void load_tensors_layers_mistral_large4();

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        anet_tensor * build_inp_embd_enc() const;
    };

    // inputs and stages shared by the decoder graphs of the heads
    struct graph_base : public llm_graph_context {
        int64_t n_embd_head;
        bool    use_iswa;
        int     sections[4];

        anet_tensor * inp_pos;

        llm_graph_input_attn_kv      * inp_attn      = nullptr;
        llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;

        graph_base(const llm_graph_params & params);

        anet_tensor * build_inject();
        void          build_inject_ctx_mix();
        void          store_inject_kv(anet_tensor * Kcur, anet_tensor * Vcur, int il);
        anet_tensor * build_inp_tokens();
        anet_tensor * build_layers(anet_tensor * inp_tokens);
        anet_tensor * build_logits(anet_tensor * cur);
        anet_tensor * build_rope(anet_tensor * cur, anet_tensor * pos, int il);
    };

    struct graph_dflash : public graph_base {
        graph_dflash(const llm_graph_params & params);
    };

    struct graph_dflash2 : public graph_base {
        graph_dflash2(const llm_graph_params & params);
    };

    struct graph_dspark : public graph_base {
        graph_dspark(const llm_graph_params & params);
    };

    struct graph_lilicorr : public graph_base {
        graph_lilicorr(const llm_graph_params & params);
    };

    struct graph_dsv4 : public lm_model_deepseek4::graph {
        graph_dsv4(const llm_graph_params & params);
    };

    // DeepSeek-V4.1 DSpark: single-pass mHC (lagged pre-mix, no hc_head), no per-head q norm
    struct graph_dsv41 : public lm_model_deepseek41::graph {
        graph_dsv41(const llm_graph_params & params);
    };

    // Mistral Large 4 DSpark: dense MLA stages, non-causal, rnn markov head
    struct graph_mistral_large4 : public llm_graph_context {
        graph_mistral_large4(const llm_graph_params & params);
    };

    // graph helpers shared by the backbones
    static anet_tensor * build_inject_inp(llm_graph_context & g, const lm_model & model);
    static anet_tensor * get_tok_embd(const llm_graph_context & g, const lm_model & model);
    static anet_tensor * get_lm_head(const llm_graph_context & g, const lm_model & model);

    // DFlash2 local conv, run by the base layers of DFlash2 and LiliCorr drafts
    static anet_tensor * build_dflash2_conv(llm_graph_context & g, anet_tensor * hidden, anet_tensor * dynamic, anet_tensor * base, int side);

    // DSpark block input from mask_embd, run by the base layers and the Mistral Large 4 graph
    static anet_tensor * build_dspark_inp_block(const llm_graph_context & g, const lm_model & model, anet_tensor * inp_tokens);

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nemochonk : public lm_model_base {
    using lm_model_base::lm_model_base;
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
        anet_tensor * build_trunk(llm_graph_input_mem_hybrid * inp);
        anet_tensor * build_mtp(llm_graph_input_mem_hybrid * inp);
        anet_tensor * build_mqa(llm_graph_input_mem_hybrid * inp, anet_tensor * x, int il);
        anet_tensor * build_moe(anet_tensor * x, anet_tensor * routed, int il);
        // the cells picked by the indexer, nullptr while the whole cache fits in top_k
        anet_tensor * build_indexer_top_k(llm_graph_input_mem_hybrid * inp, anet_tensor * x, int il);
        anet_tensor * build_gdp(llm_graph_input_rs * inp, anet_tensor * x, int il);
    };
};

struct lm_model_mistral_large4 : public lm_model_base {
    lm_model_mistral_large4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params_indexer(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mistral4 : public lm_model_deepseek2 {
    lm_model_mistral4(const struct lm_model_params & params) : lm_model_deepseek2(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_deepseek2

    using graph = lm_model_deepseek2::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_chatglm : public lm_model_base {
    lm_model_chatglm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_glm4 : public lm_model_base {
    lm_model_glm4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_glm4_moe : public lm_model_base {
    lm_model_glm4_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_bitnet : public lm_model_base {
    lm_model_bitnet(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_t5 : public lm_model_base {
    lm_model_t5(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_t5encoder : public lm_model_base {
    lm_model_t5encoder(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_t5::graph<true>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_cohere_asr_v2 : public lm_model_base {
    lm_model_cohere_asr_v2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_jais : public lm_model_base {
    lm_model_jais(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_jais2 : public lm_model_base {
    lm_model_jais2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nemotron : public lm_model_base {
    lm_model_nemotron(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nemotron_h : public lm_model_base {
    lm_model_nemotron_h(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
        anet_tensor * build_ffn_layer(anet_tensor * cur, int il);
        anet_tensor * build_attention_layer(anet_tensor * cur, llm_graph_input_attn_kv * inp_attn,
            int64_t n_embd_head, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nemotron_h_moe : public lm_model_nemotron_h {
    lm_model_nemotron_h_moe(const struct lm_model_params & params) : lm_model_nemotron_h(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_nemotron_h
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    using graph = lm_model_nemotron_h::graph;

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_metis16 : public lm_model_base {
    lm_model_metis16(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    uint32_t n_pass       = 1;
    uint32_t n_stream     = 1;
    uint32_t n_mem        = 0;
    uint32_t n_route      = 0;
    uint32_t n_layer_phys = 0;
    float    cont_limit   = 0.0f;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);

        // memory bank of the current forward: keys [n_mem, n_entry, n_tokens], values [n_entry, n_mem, n_tokens]
        anet_tensor * bank_k  = nullptr;
        anet_tensor * bank_vt = nullptr;

        anet_tensor * stream_mean(anet_tensor * x) const;
        anet_tensor * hc_read(anet_tensor * x, anet_tensor * mix, anet_tensor * read, anet_tensor * norm, int p, anet_tensor ** mixed, int il) const;
        anet_tensor * hc_write(anet_tensor * mixed, anet_tensor * write, anet_tensor * update, int p) const;
        anet_tensor * mem_read(const lm_model_metis16 & model, anet_tensor ** x) const;
        void          mem_write(const lm_model_metis16 & model, anet_tensor * x, anet_tensor * summary,
                                anet_tensor * entropy, anet_tensor * confidence, anet_tensor * cont, int entry);
        anet_tensor * route_features(const lm_model_metis16 & model, anet_tensor * state, anet_tensor * summary,
                                     anet_tensor * diff, anet_tensor * history) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_exaone : public lm_model_base {
    lm_model_exaone(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_exaone4 : public lm_model_base {
    lm_model_exaone4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_exaone_moe : public lm_model_base {
    lm_model_exaone_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_rwkv6 : public lm_model_base {
    lm_model_rwkv6(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv6_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_rwkv6qwen2 : public lm_model_base {
    lm_model_rwkv6qwen2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv6_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_rwkv7 : public lm_model_base {
    lm_model_rwkv7(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv7_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_arwkv7 : public lm_model_base {
    lm_model_arwkv7(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv7_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_granite : public lm_model_base {
    lm_model_granite(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

    private:
        anet_tensor * build_attention_layer(
                  anet_tensor             * cur,
                  anet_tensor             * inp_pos,
                  llm_graph_input_attn_kv * inp_attn,
            const int64_t                 n_embd_head,
            const int                     il);

        anet_tensor * build_layer_ffn(
                  anet_tensor       * cur,
                  anet_tensor       * inpSA,
            const int                 il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_granite_moe : public lm_model_base {
    lm_model_granite_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_granite::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_granite_switch : public lm_model_base {
    lm_model_granite_switch(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    uint32_t n_adapters    = 0;
    uint32_t max_lora_rank = 0;
    float    router_gain   = 15.0f;

    std::unordered_map<lm_token, int32_t>     adapter_token_to_slot;
    std::unordered_map<lm_token, lm_token> adapter_token_to_substitute;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

    private:
        anet_tensor * build_switched_lora_delta(
                  anet_tensor * lora_a,
                  anet_tensor * lora_b,
                  anet_tensor * cur,
                  anet_tensor * ids);

        anet_tensor * build_switched_lora_mm(
                  anet_tensor * w,
                  anet_tensor * lora_a,
                  anet_tensor * lora_b,
                  anet_tensor * cur,
                  anet_tensor * ids);

        anet_tensor * build_attention_layer(
                  anet_tensor             * cur,
                  anet_tensor             * inp_pos,
                  anet_tensor             * adapter_ids,
                  llm_graph_input_attn_kv * inp_attn,
            const int64_t                 n_embd_head,
            const int                     il);

        anet_tensor * build_layer_ffn(
                  anet_tensor       * cur,
                  anet_tensor       * inpSA,
                  anet_tensor       * adapter_ids,
            const int                 il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_minicpm : public lm_model_base {
    lm_model_minicpm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_granite::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_granite_hybrid : public lm_model_base {
    lm_model_granite_hybrid(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
        anet_tensor * build_layer_ffn(anet_tensor * cur, anet_tensor * inpSA, const int il);
        anet_tensor * build_attention_layer(anet_tensor * cur, anet_tensor * inp_pos, llm_graph_input_attn_kv * inp_attn,
            const int64_t n_embd_head, const int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_granite_swa : public lm_model_base {
    lm_model_granite_swa(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

    private:
        anet_tensor * build_attention_layer(
                  anet_tensor                  * cur,
                  anet_tensor                  * inp_pos,
                  llm_graph_input_attn_kv_iswa * inp_attn,
            const int64_t                        n_embd_head,
            const int                            il);

        anet_tensor * build_layer_ffn(
                  anet_tensor * cur,
                  anet_tensor * inpSA,
            const int           il);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_chameleon : public lm_model_base {
    lm_model_chameleon(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_wavtokenizer_dec : public lm_model_base {
    lm_model_wavtokenizer_dec(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_plm : public lm_model_base {
    lm_model_plm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_limite : public lm_model_base {
    lm_model_limite(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_hrm_text : public lm_model_base {
    lm_model_hrm_text(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        anet_tensor * build_stack(
                llm_graph_input_attn_kv * inp_attn,
                        anet_tensor * inp_pos,
                        anet_tensor * cur,
                                int   slot_base) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_bailingmoe : public lm_model_base {
    lm_model_bailingmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_bailingmoe2 : public lm_model_base {
    lm_model_bailingmoe2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_bailingmoe3 : public lm_model_base {
    lm_model_bailingmoe3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // causal conv1d over one of Q/K/V, qkv selects which third of the conv state row is used
        anet_tensor * build_causal_conv1d(llm_graph_input_rs * inp_rs, anet_tensor * conv_states_all, anet_tensor * conv_state_all,
                                          int64_t qkv, anet_tensor * x, anet_tensor * proj_w, anet_tensor * conv_w,
                                          int64_t d_conv, int64_t head_dim, int64_t n_head, int64_t n_seq_tokens, int64_t n_seqs, int il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_seed_oss : public lm_model_base {
    lm_model_seed_oss(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_dots1 : public lm_model_base {
    lm_model_dots1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_arcee : public lm_model_base {
    lm_model_arcee(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_afmoe : public lm_model_base {
    lm_model_afmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_minicpm5_moe : public lm_model_base {
    lm_model_minicpm5_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_ergo : public lm_model_base {
    lm_model_ergo(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_beam : public lm_model_base {
    lm_model_beam(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_ricursive : public lm_model_base {
    lm_model_ricursive(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_laguna : public lm_model_base {
    lm_model_laguna(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_ernie4_5 : public lm_model_base {
    lm_model_ernie4_5(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_ernie4_5_moe : public lm_model_ernie4_5 {
    lm_model_ernie4_5_moe(const struct lm_model_params & params) : lm_model_ernie4_5(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_ernie4_5

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_paddleocr : public lm_model_ernie4_5 {
    lm_model_paddleocr(const struct lm_model_params & params) : lm_model_ernie4_5(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_ernie4_5

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_hunyuan_moe : public lm_model_base {
    lm_model_hunyuan_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_hy_v3 : public lm_model_base {
    lm_model_hy_v3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_hy_v4 : public lm_model_base {
    lm_model_hy_v4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        // iHC (independent Hyper-Connections): pre reduces the hc streams to one and returns the
        // per-stream post gates, post writes the sublayer output back into the streams, head
        // collapses the streams before the final norm.
        struct hc_pre {
            anet_tensor * cur;   // the collapsed stream
            anet_tensor * post;  // per-stream post gates, feeds build_hc_post
        };

        hc_pre build_hc_pre(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base,
                int il) const;

        anet_tensor * build_hc_post(
                anet_tensor * x,
                anet_tensor * residual,
                anet_tensor * post,
                int il) const;

        anet_tensor * build_hc_head(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base) const;

        anet_tensor * build_attention(
                llm_graph_input_attn_k * inp_attn,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                float kq_scale,
                int il) const;

        // DSA lightning indexer: top-k KV positions for this layer. Only "full" layers compute
        // it, "shared" layers reuse the last preceding full layer result through last_top_k.
        anet_tensor * build_indexer_top_k(
                llm_graph_input_attn_k_dsa * inp_attn_dsa,
                anet_tensor * cur,
                anet_tensor * qr,
                anet_tensor * inp_pos,
                int il) const;

        // the attention output and the top-k to carry to the following "shared" layers
        struct attn_dsa {
            anet_tensor * cur;
            anet_tensor * top_k;
        };

        attn_dsa build_attention_dsa(
                llm_graph_input_attn_k_dsa * inp_attn_dsa,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                anet_tensor * last_top_k,
                float kq_scale,
                int il) const;
    };

    lm_rope_params get_rope_params_indexer(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// hy_v4 iHC, gated MLA and sinks, with sparse and sliding-window layers, sandwich norms and latent routed experts
struct lm_model_hy_v4_flash : public lm_model_base {
    lm_model_hy_v4_flash(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    // -1 when the layer has no Engram module, else its index among the Engram layers
    int engram_index(int il) const;

    // n-gram hash of module e: one row id and one validity per (token, column)
    void engram_hash(int e, const lm_ubatch & ubatch, const std::vector<lm_token> & prev,
            std::vector<int32_t> & ids, std::vector<float> & valid) const;

    class llm_graph_input_pool;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);

        // iHC, same layout as hy_v4
        struct hc_pre {
            anet_tensor * cur;
            anet_tensor * post;
        };

        // reduce the hc streams to one, weighted by the pre gates
        anet_tensor * build_hc_reduce(
                anet_tensor * x,
                anet_tensor * weights,
                int il) const;

        hc_pre build_hc_pre(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base,
                int il) const;

        anet_tensor * build_hc_post(
                anet_tensor * x,
                anet_tensor * residual,
                anet_tensor * post,
                int il) const;

        anet_tensor * build_hc_head(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base) const;

        anet_tensor * build_attention(
                const lm_model & model,
                llm_graph_input_attn_k_dsa_iswa * inp_attn,
                llm_graph_input_pool * inp_pool,
                anet_tensor * cur,
                anet_tensor * inp_pos,
                int il);

        llm_graph_input_pool * build_inp_pool(llm_graph_input_attn_k_dsa_iswa * inp_attn);

        // rotate only the trailing n_rot of each indexer head
        anet_tensor * build_indexer_rope(anet_tensor * x, anet_tensor * pos, int64_t n_idx,
                float freq_base, int il) const;

        // the kq_mask of the sparse layer, opened on the best scored pools plus the token's own pool
        anet_tensor * build_pool_select(
                anet_tensor * cur,
                anet_tensor * qr,
                anet_tensor * inp_pos,
                float freq_base,
                const lm_layer & layer,
                llm_graph_input_attn_k_dsa_iswa * inp_attn,
                llm_graph_input_pool * inp_pool,
                anet_tensor * kq_mask,
                int il);

        // routed experts run at n_expert_latent, the router and the shared expert at n_embd
        anet_tensor * build_latent_moe(
                const lm_model & model,
                anet_tensor * cur,
                int il) const;

        // Engram adds its delta to the hc streams before the attention
        anet_tensor * build_engram(
                const lm_model & model,
                anet_tensor * x,
                anet_tensor * rows,
                anet_tensor * valid,
                int il) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_hunyuan_vl : public lm_model_base {
    lm_model_hunyuan_vl(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_hunyuan_dense : public lm_model_hunyuan_vl {
    lm_model_hunyuan_dense(const struct lm_model_params & params) : lm_model_hunyuan_vl(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_hunyuan_vl

    using graph = lm_model_hunyuan_vl::graph;

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_smollm3 : public lm_model_base {
    lm_model_smollm3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_openai_moe : public lm_model_base {
    lm_model_openai_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_falcon_h1 : public lm_model_base {
    lm_model_falcon_h1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_inkling2 : public lm_model_base {
    lm_model_inkling2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    // the layers stored in the file
    virtual int n_layer_phys() const { return hparams.n_layer(); }

    // message controllers of the q, k, v and ffn inputs of a looped layer (inkling2_loop)
    enum { LOOP_CTRL_Q, LOOP_CTRL_K, LOOP_CTRL_V, LOOP_CTRL_FFN, LOOP_CTRL_COUNT };

    struct loop_layer {
        anet_tensor * msg_query = nullptr;
        anet_tensor * ctrl_down[LOOP_CTRL_COUNT]   = {};
        anet_tensor * ctrl_gain[LOOP_CTRL_COUNT]   = {};
        anet_tensor * ctrl_forget[LOOP_CTRL_COUNT] = {};
    };

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
        anet_tensor * mix(const std::vector<anet_tensor *> & blocks, anet_tensor * cur, anet_tensor * query, int il);
        anet_tensor * mix_query(anet_tensor * mixed, int q);
        anet_tensor * clip(anet_tensor * cur, anet_tensor * scale, float threshold);
        anet_tensor * convolve(
                anet_tensor * cur,
                anet_tensor * weight,
                anet_tensor * dynamic,
                anet_tensor * state,
                anet_tensor * history,
                llm_graph_input_rs * inp,
                int64_t offset);
        anet_tensor * control(anet_tensor * cur, anet_tensor * message, const loop_layer & loop, int ctrl);

    protected:
        // the helpers alone, a derived graph builds its own body
        struct no_build {};
        graph(const llm_graph_params & params, no_build) : llm_graph_context(params) {}

        // the inputs and the token embeddings
        anet_tensor * build_inputs();
        // cache slot il of physical layer ip; messages, the output of mix(), are mixed into its inputs
        anet_tensor * build_layer(int il, int ip, anet_tensor * cur, std::vector<anet_tensor *> & blocks,
                anet_tensor * messages = nullptr, const loop_layer * loop = nullptr);
        void build_output(anet_tensor * cur, const std::vector<anet_tensor *> & blocks);

        llm_graph_input_mem_hybrid_iswa_rel * inp  = nullptr;
        llm_graph_input_rs                  * recr = nullptr;

        anet_tensor * inp_out_ids = nullptr;
        anet_tensor * tau         = nullptr; // log-scaled positions

        // the normalized state stacks of mix(), keyed by their tensors
        anet_tensor * mix_stack(const std::vector<anet_tensor *> & list);
        std::map<std::vector<anet_tensor *>, anet_tensor *> mix_stacks;

        std::map<int64_t, anet_tensor *> zero_sinks; // by head count
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// the cache slots after the physical layers repeat the core [core_start, core_end) for each later pass
struct lm_model_inkling2_loop : public lm_model_inkling2 {
    lm_model_inkling2_loop(const struct lm_model_params & params) : lm_model_inkling2(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    void post_arch_tensors(lm_model_loader & ml) override;

    int n_layer_phys() const override { return n_phys; }
    int layer_phys(int il) const;

    int      n_phys     = 0;
    uint32_t core_start = 0;
    uint32_t core_end   = 0;
    uint32_t n_passes   = 0;
    uint32_t gate_rank  = 0;
    bool     varying    = false; // trained for a varying number of passes

    // indexed by physical layer - core_start
    std::vector<loop_layer> loop_layers;

    struct graph : public lm_model_inkling2::graph {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_lfm2 : public lm_model_base {
    lm_model_lfm2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    template <bool iswa>
    struct graph : public llm_build_lfm_base {
        graph(const llm_graph_params & params);
    };

    // non-causal trunk without memory, then the decision head
    struct graph_decision : public llm_graph_context {
        graph_decision(const llm_graph_params & params);

        anet_tensor * build_decision_head(
                anet_tensor * inp,
                llm_graph_input_attn_no_cache * inp_attn,
                anet_tensor * inp_out_ids);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_lfm2moe : public lm_model_base {
    lm_model_lfm2moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    using graph = lm_model_lfm2::graph<iswa>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_quark : public lm_model_base {
    lm_model_quark(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_build_lfm_base {
        graph(const llm_graph_params & params);

        // multi-head gated value residual: mixes the anchor values of layer 0 into the values of layer il
        anet_tensor * build_value_residual(anet_tensor * x, anet_tensor * v, anet_tensor * v0_t, int il);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_lfm3 : public lm_model_base {
    lm_model_lfm3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    // decision: d1, the prompt read in one batch, no memory
    template <bool decision>
    struct graph : public llm_build_lfm_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_zaya1 : public lm_model_base {
    lm_model_zaya1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);

        anet_tensor * build_cca_block(const lm_model & model, anet_tensor * cur, anet_tensor * inp_pos,
                llm_graph_input_mem_hybrid * inp, int il);
        anet_tensor * build_router_moe(const lm_model & model, anet_tensor * cur, anet_tensor *& router_state, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_smallthinker : public lm_model_base {
    lm_model_smallthinker(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_grovemoe : public lm_model_base {
    lm_model_grovemoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_apertus : public lm_model_base {
    lm_model_apertus(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_minimax_01 : public lm_model_base {
    lm_model_minimax_01(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const lm_memory_params &, const lm_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_minimax_m2 : public lm_model_base {
    lm_model_minimax_m2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct msa_params {
    int blk;
    int topk_blocks;
    int local;
};

struct lm_model_minimax_m3 : public lm_model_base {
    lm_model_minimax_m3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;
    msa_params msa_p;
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        anet_tensor * build_attn_msa_fa(
                anet_tensor * q_cur,   // [D, HQ, S] f32
                anet_tensor * k,       // [D, n_keys, 1, C]  C = HKV or HKV*n_stream
                anet_tensor * v,       // [D, n_keys, 1, C]
                anet_tensor * mask,    // [n_keys, R, 1, C] f16, R = HQ*T/(Gp*C)
                int64_t Gp, float kq_scale, int il) const;
    };
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_cogvlm : public lm_model_base {
    lm_model_cogvlm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_pangu_embed : public lm_model_base {
    lm_model_pangu_embed(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen3next : public lm_model_base {
    lm_model_qwen3next(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;
    memory_layers get_memory_layers(const lm_memory_params &, const lm_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        anet_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                            int   il);

        anet_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_layer_ffn(
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_norm_gated(
                    anet_tensor * input,
                    anet_tensor * weights,
                    anet_tensor * gate,
                            int   layer);

        // returns pair of qkv, z
        std::pair<anet_tensor *, anet_tensor *> build_qkvz(
                    anet_tensor * input,
                            int   il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen35 : public lm_model_base {
    lm_model_qwen35(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;
    memory_layers get_memory_layers(const lm_memory_params &, const lm_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        anet_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                    anet_tensor * inp_out_ids,
                            int   il);

        anet_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_layer_ffn(
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_norm_gated(
                    anet_tensor * input,
                    anet_tensor * weights,
                    anet_tensor * gate,
                            int   layer);

        // returns pair of qkv, z
        std::pair<anet_tensor *, anet_tensor *> build_qkvz(
                    anet_tensor * input,
                            int   il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// joint decision head of clef, on top of the final hidden states of a backbone evaluated without memory
struct lm_clef_head {
    struct attn {
        anet_tensor * wq = nullptr;
        anet_tensor * bq = nullptr;
        anet_tensor * wk = nullptr;
        anet_tensor * bk = nullptr;
        anet_tensor * wv = nullptr;
        anet_tensor * bv = nullptr;
        anet_tensor * wo = nullptr;
        anet_tensor * bo = nullptr;
    };

    struct norm {
        anet_tensor * w = nullptr;
        anet_tensor * b = nullptr;
    };

    // the first n_layer_routing blocks have no self attention
    struct head_layer {
        norm self_norm;
        attn self_attn;
        norm cross_norm;
        norm cross_norm_kv; // routing blocks only
        attn cross_attn;
        norm ffn_norm;
        anet_tensor * ffn_up     = nullptr;
        anet_tensor * ffn_up_b   = nullptr;
        anet_tensor * ffn_down   = nullptr;
        anet_tensor * ffn_down_b = nullptr;
    };

    uint32_t n_layer_routing = 0;
    uint32_t n_layer_joint   = 0;
    uint32_t n_head_decision = 0;

    std::vector<head_layer> head_layers; // routing blocks, then joint blocks

    norm hidden_norm;
    norm option_summary_norm;
    norm field_norm;
    norm option_norm;

    anet_tensor * proj_memory          = nullptr;
    anet_tensor * proj_question        = nullptr;
    anet_tensor * proj_option_question = nullptr;
    anet_tensor * proj_global          = nullptr;
    anet_tensor * proj_option_context  = nullptr;
    anet_tensor * proj_option_lexical  = nullptr;
    anet_tensor * scales               = nullptr; // prior scale, joint scale, residual gate
    anet_tensor * type_embd            = nullptr;
    anet_tensor * scorer               = nullptr;
    anet_tensor * scorer_b             = nullptr;
    anet_tensor * scorer_out           = nullptr;
    anet_tensor * scorer_out_b         = nullptr;
    anet_tensor * output_lexical       = nullptr;

    class input_decision;

    void load_hparams(lm_model_loader & ml, lm_hparams & hparams);
    void load_tensors(lm_model_loader & ml, lm_model_base & model);

    // causal mask by batch order, for the attention layers of the backbone
    static llm_graph_input_attn_no_cache * build_attn_inp_causal(const llm_graph_context & ctx);

    // hidden: [n_embd, n_tokens]
    // set res->t_embd_span to the score of each span, see lm_batch_ext_set_pool_span_type()
    // returns [1, n_tokens], unused without spans
    anet_tensor * build(const llm_graph_context & ctx, anet_tensor * hidden) const;

private:
    anet_tensor * build_head_norm(const llm_graph_context & ctx, anet_tensor * cur, const norm & n) const;
    anet_tensor * build_head_attn(const llm_graph_context & ctx, anet_tensor * q, anet_tensor * kv, const attn & a, anet_tensor * kq_mask = nullptr) const;
    anet_tensor * build_head_ffn (const llm_graph_context & ctx, anet_tensor * cur, const head_layer & layer) const;
};

// Qwen3.5 backbone evaluated without memory, with a joint decision head on top of its hidden states
struct lm_model_clef : public lm_model_qwen35 {
    lm_model_clef(const struct lm_model_params & params) : lm_model_qwen35(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    lm_clef_head head;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        anet_tensor * build_layer_attn(
        llm_graph_input_attn_no_cache * inp_attn,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                            int   il);

        anet_tensor * build_layer_attn_linear(
                    anet_tensor * cur,
                            int   il);

        const lm_model_clef & model;
    };

    bool has_lm_head() const override { return false; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Qwen3-Omni thinker (Qwen3 MoE) backbone evaluated without memory, with the clef decision head
struct lm_model_clef_omni : public lm_model_qwen3vlmoe {
    lm_model_clef_omni(const struct lm_model_params & params) : lm_model_qwen3vlmoe(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    lm_clef_head head;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    bool has_lm_head() const override { return false; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen4exp : public lm_model_base {
    lm_model_qwen4exp(const struct lm_model_params & params) : lm_model_base(params) {}

    class llm_graph_input_kpool;

    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    protected:
        // the helpers alone, graph_mtp builds its own body
        struct no_build {};
        graph(const llm_graph_params & params, no_build) :
            llm_build_delta_net_base(params) {}

        // HC replaces every layer norm: residual is [n_embd, hc, n_tokens]
        struct hc_mix {
            anet_tensor * cur;     // the mixed [n_embd, T] stream
            anet_tensor * inject;  // [hc, T] scatter weights, null when the inject weights are null
        };

        hc_mix build_hc_mix(
                    anet_tensor * x,
                    anet_tensor * w_norm,
                    anet_tensor * w_down,
                    anet_tensor * w_up,
                    anet_tensor * w_inject,
                    anet_tensor * w_down_inject, // [w_down | w_inject] in one weight, can be null
                            int   il);

        anet_tensor * build_hc_combine(
                    anet_tensor * residual,
                    anet_tensor * block_out,
                    anet_tensor * inject,
                            int   il);

        anet_tensor * build_layer_attn(
              llm_graph_input_attn_kv * inp_attn,
  const lm_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                            int   il);

        // dense self-attention over the cells the QSA mask keeps, or over the per-token lists of sel_rows
        anet_tensor * build_attn_qsa(
        llm_graph_input_attn_kv * inp,
                    anet_tensor * q_cur,
                    anet_tensor * k_cur,
                    anet_tensor * v_cur,
                    anet_tensor * sel,
                    anet_tensor * sel_rows,
                        int64_t   n_sel,
                          float   kq_scale,
                            int   il);

        // the QSA layers share one set of k-pool inputs, see lm_memory_hybrid_idx
        llm_graph_input_kpool * build_inp_kpool(const lm_memory_hybrid_idx_context * mctx_hyb);

        // without memory: the ubatch holds the whole sequence, the cells are its tokens
        llm_graph_input_kpool * build_inp_kpool_no_mem();

        // QSA: the additive mask [n_kv, n_tokens] of the top blocks and the tail
        // with inp_kpool->n_group > 0: the selected cells per group of n_group tokens in sel_rows [n_res, n_groups]
        // and each token's mask over its group's list [n_res, n_groups*n_group], the last group padded with -inf rows
        anet_tensor * build_qsa_sel(
  const lm_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                    anet_tensor ** sel_rows,
                            int   il);

        anet_tensor * build_qsa_sel_no_mem(
          llm_graph_input_kpool * inp_kpool,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                            int   il);

        anet_tensor * build_qsa_mask(
          llm_graph_input_kpool * inp_kpool,
                    anet_tensor * pooled,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                    anet_tensor ** sel_rows,
                            int   il);

        anet_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_layer_ffn(
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_norm_gated(
                    anet_tensor * input,
                    anet_tensor * weights,
                    anet_tensor * gate,
                            int   layer);

        // build_rs writes the state tensor in place, so one gather per cache tensor is reused
        std::map<anet_tensor *, anet_tensor *> rs_rows;

        // one conv history per cache tensor: delta-net and PLE each have their own
        anet_tensor * build_conv_state_at(
             llm_graph_input_rs * inp,
                    anet_tensor * conv_states_all,
                    anet_tensor * x,
                        int64_t   state_cols,
                        int64_t   channels,
                            int   il);

        anet_tensor * build_inp_ple(
  const lm_memory_hybrid_idx_context * mctx_hyb);

        anet_tensor * build_ple(
             llm_graph_input_rs * inp,
                    anet_tensor * emb,
                    anet_tensor * hidden,
                            int   il);

        // returns pair of qkv, z
        std::pair<anet_tensor *, anet_tensor *> build_qkvz(
                    anet_tensor * input,
                        int64_t   n_seq_tokens,
                        int64_t   n_seqs,
                            int   il);
    };

    // MTP draft head: one QSA block after the trunk, fed by the trunk's hc-wide residual
    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Qwen4 MoE backbone evaluated without memory, with the clef decision head
struct lm_model_clef2 : public lm_model_qwen4exp {
    lm_model_clef2(const struct lm_model_params & params) : lm_model_qwen4exp(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_memory_i * create_memory(const lm_memory_params &, const lm_cparams &) const override { return nullptr; }

    lm_clef_head head;

    struct graph : public lm_model_qwen4exp::graph {
        graph(const llm_graph_params & params);
    };

    bool has_lm_head() const override { return false; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen35moe : public lm_model_base {
    lm_model_qwen35moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;
    memory_layers get_memory_layers(const lm_memory_params &, const lm_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        anet_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                    anet_tensor * inp_out_ids,
                            int   il);

        anet_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_layer_ffn(
                    anet_tensor * cur,
                            int   il);

        anet_tensor * build_norm_gated(
                    anet_tensor * input,
                    anet_tensor * weights,
                    anet_tensor * gate,
                            int   layer);

        // returns pair of qkv, z
        std::pair<anet_tensor *, anet_tensor *> build_qkvz(
                    anet_tensor * input,
                            int   il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_clover_moe : public lm_model_base {
    lm_model_clover_moe(const lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const lm_memory_params &, const lm_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        anet_tensor * build_layer_attn(llm_graph_input_attn_kv * inp_attn, anet_tensor * cur, anet_tensor * inp_pos, int il);
        anet_tensor * build_layer_attn_linear(llm_graph_input_rs * inp, anet_tensor * cur, int il);
        anet_tensor * build_layer_ffn(anet_tensor * cur, int il);
        anet_tensor * build_norm_gated(anet_tensor * input, anet_tensor * weights, anet_tensor * gate, int il);
        std::pair<anet_tensor *, anet_tensor *> build_qkvz(anet_tensor * input, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mistral3 : public lm_model_base {
    lm_model_mistral3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    class input_t_cond; // voxtral realtime: time conditioning of the ada rms norm

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mimo2 : public lm_model_base {
    lm_model_mimo2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_kimi_k3 : public lm_model_base {
    lm_model_kimi_k3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // Cross-layer residual attention (K3's `_apply_attn_res`).
        anet_tensor * resi_stack = nullptr;

        void          res_push(anet_tensor * cur, int64_t n_embd, int64_t n_tokens);
        anet_tensor * res_mix(anet_tensor * cur, anet_tensor * score_w,
                              int64_t n_tokens, int il);

        anet_tensor * build_kda_layer(anet_tensor * cur, const lm_layer & layer,
                                      llm_graph_input_rs * inp_rs,
                                      int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                      int64_t d_inner, int64_t n_seq_tokens, int64_t n_seqs, int il);

        anet_tensor * build_mla_layer(anet_tensor * cur, const lm_layer & layer,
                                      llm_graph_input_attn_k  * inp_attn_k,
                                      llm_graph_input_attn_kv * inp_attn_kv,
                                      int64_t n_embd_head_k_mla, int64_t n_embd_head_v_mla,
                                      int64_t kv_lora_rank, int64_t n_embd_head_qk_rope,
                                      int64_t n_embd_head_qk_nope, float kq_scale, int il);

        anet_tensor * build_latent_moe(anet_tensor * cur, const lm_layer & layer,
                                       int64_t n_embd_latent, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Kimi-K3.1: Kimi-K3 with a lightning indexer and top-k sparse attention on the full-attention layers
struct lm_model_kimi_k31 : public lm_model_base {
    lm_model_kimi_k31(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }
    memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // Cross-layer residual attention (kimi-k3's `_apply_attn_res`).
        anet_tensor * resi_stack = nullptr;

        void          res_push(anet_tensor * cur, int64_t n_embd, int64_t n_tokens);
        anet_tensor * res_mix(anet_tensor * cur, anet_tensor * score_w,
                              int64_t n_tokens, int il);

        anet_tensor * build_kda_conv1d(llm_graph_input_rs * inp_rs,
                                       anet_tensor * conv_states_all, anet_tensor * conv_state_all,
                                       int64_t qkv, anet_tensor * x, anet_tensor * proj_w, anet_tensor * conv_w,
                                       int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                       int64_t n_seq_tokens, int64_t n_seqs, int il);

        anet_tensor * build_kda_layer(anet_tensor * cur, const lm_layer & layer,
                                      llm_graph_input_rs * inp_rs,
                                      int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                      int64_t d_inner, int64_t n_seq_tokens, int64_t n_seqs, int il);

        struct dsa_out {
            anet_tensor * out;
            anet_tensor * sel;
        };

        dsa_out build_dsa_layer(anet_tensor * cur, const lm_layer & layer,
                                const lm_kv_cache_context * mctx_idx,
                                llm_graph_input_attn_k * inp_attn,
                                anet_tensor * prev_sel,
                                int64_t n_embd_head_k_mla, int64_t kv_lora_rank,
                                int64_t n_embd_head_qk_rope,
                                int64_t n_embd_head_qk_nope, float kq_scale, int il);

        anet_tensor * build_latent_moe(anet_tensor * cur, const lm_layer & layer,
                                       int64_t n_embd_latent, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_raon1_mini : public lm_model_base {
    lm_model_raon1_mini(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        anet_tensor * helmert    = nullptr;
        anet_tensor * identity   = nullptr;
        anet_tensor * chart_base = nullptr;

        anet_tensor * build_hc_pre(anet_tensor * x, anet_tensor * fn, anet_tensor * scale,
                                   anet_tensor * base, anet_tensor ** post, anet_tensor ** comb, int il);

        anet_tensor * build_hc_post(anet_tensor * x, anet_tensor * branch,
                                    anet_tensor * post, anet_tensor * comb, int il);

        anet_tensor * build_rda_gate(anet_tensor * x, anet_tensor * ssm_a);

        anet_tensor * build_rda_layer(anet_tensor * cur, const lm_layer & layer,
                                      llm_graph_input_rs * inp_rs, int il);

        anet_tensor * build_mla_layer(anet_tensor * cur, const lm_layer & layer,
                                      llm_graph_input_attn_k * inp_attn_k, int il);

        anet_tensor * build_situ_ffn(anet_tensor * cur, anet_tensor * up, anet_tensor * gate,
                                     anet_tensor * down, int il);
    };
};

struct lm_model_glm5_next : public lm_model_base {
    lm_model_glm5_next(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }
    lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const override;

    // k-pool indexer inputs on top of the generic hybrid input
    class llm_graph_input_kpool;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // build the helpers without the trunk, so graph_mtp can reuse them
        struct no_build {};
        graph(const llm_graph_params & params, no_build);

        // collapse the hc streams with per-stream weights
        anet_tensor * build_hc_pre(
                anet_tensor * x,
                anet_tensor * weights,
                int il) const;

        // mean over the hyper-connection streams: [n_embd, hc, n_tokens] -> [n_embd, n_tokens]
        anet_tensor * build_hc_mean(anet_tensor * x) const;

        // all outputs of the hc mix builder: cur is the collapsed input, post / comb feed build_hc_post
        struct hc_pre {
            anet_tensor * cur;
            anet_tensor * post;
            anet_tensor * comb;
        };

        hc_pre build_hc_pre(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base,
                int il) const;

        anet_tensor * build_hc_post(
                anet_tensor * x,
                anet_tensor * residual,
                anet_tensor * post,
                anet_tensor * comb,
                int il) const;

        anet_tensor * build_hc_sinkhorn(
                anet_tensor * comb,
                int il) const;

        llm_graph_input_kpool * build_inp_kpool(const lm_memory_hybrid_idx_context * mctx_hyb);

        anet_tensor * build_kda_layer(anet_tensor * cur, const lm_layer & layer,
                                      llm_graph_input_rs * inp_rs,
                                      int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                      int64_t d_inner, int64_t n_seq_tokens, int64_t n_seqs, int il);

        // causal conv1d over one of Q/K/V, qkv selects which third of the conv state row is used
        anet_tensor * build_kda_conv1d(llm_graph_input_rs * inp_rs, anet_tensor * conv_states_all, anet_tensor * conv_state_all,
                                       int64_t qkv, anet_tensor * x, anet_tensor * proj_w, anet_tensor * conv_w,
                                       int64_t d_conv, int64_t head_dim, int64_t n_head_kda, int64_t n_seq_tokens, int64_t n_seqs, int il);

        anet_tensor * build_kpool_select(anet_tensor * cur, anet_tensor * qr, const lm_layer & layer,
                                         const lm_memory_hybrid_idx_context * mctx_hyb, llm_graph_input_kpool * inp_kpool, int il);

        // attention output (cur) and the selection to carry to the next shared layer (sel)
        struct dsa_out {
            anet_tensor * cur;
            anet_tensor * sel;
        };

        dsa_out build_dsa_layer(anet_tensor * cur, const lm_layer & layer,
                                const lm_memory_hybrid_idx_context * mctx_hyb, llm_graph_input_attn_k * inp_attn,
                                llm_graph_input_kpool * inp_kpool, anet_tensor * prev_sel, int il);

    };

    // the NextN / MTP draft head: one DSA block appended after the trunk
    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_kimi_linear : public lm_model_base {
    lm_model_kimi_linear(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        std::pair<anet_tensor *, anet_tensor *> build_kda_autoregressive(
                    anet_tensor * q,
                    anet_tensor * k,
                    anet_tensor * v,
                    anet_tensor * gk,
                    anet_tensor * beta,
                    anet_tensor * state,
                            int   il);

        std::pair<anet_tensor *, anet_tensor *> build_kda_chunking(
                    anet_tensor * q,
                    anet_tensor * k,
                    anet_tensor * v,
                    anet_tensor * gk,
                    anet_tensor * beta,
                    anet_tensor * state,
                    anet_tensor * causal_mask,
                    anet_tensor * identity,
                    anet_tensor * diag_mask,
                            int   il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_step35 : public lm_model_base {
    lm_model_step35(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_spark2_5 : public lm_model_base {
    lm_model_spark2_5(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_k2_horizon : public lm_model_base {
    lm_model_k2_horizon(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        anet_tensor * build_routed_value(const lm_layer & layer, anet_tensor * cur, int il) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_bienenelfe1 : public lm_model_base {
    lm_model_bienenelfe1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_domyn_edge : public lm_model_base {
    lm_model_domyn_edge(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;
    lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};
