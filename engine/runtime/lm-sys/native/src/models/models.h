#pragma once

#include "lm-model.h"
#include "lm-graph.h"
#include "lm-model-loader.h"

// note: almost all graphs require at least sqrtf, so include cmath globally
#include <cmath>

//
// base classes
//

struct llm_build_mamba_base : public llm_graph_context {
    llm_build_mamba_base(const llm_graph_params & params);

    virtual ~llm_build_mamba_base() = default;

    anet_tensor * build_mamba_layer(llm_graph_input_rs * inp, anet_tensor * cur, const lm_model & model, const lm_ubatch & ubatch, int il);
    anet_tensor * build_mamba2_layer(llm_graph_input_rs * inp, anet_tensor * cur, const lm_model & model, const lm_ubatch & ubatch, int il) const;

};

struct llm_build_delta_net_base : public llm_graph_context {
    llm_build_delta_net_base(const llm_graph_params & params);

    virtual ~llm_build_delta_net_base() = default;

    // returns pair of output and new state
    std::pair<anet_tensor *, anet_tensor *> build_delta_net_chunking(
                anet_tensor * q,
                anet_tensor * k,
                anet_tensor * v,
                anet_tensor * g,
                anet_tensor * b,
                anet_tensor * s,
                        int   il);

    // returns pair of output and new state
    std::pair<anet_tensor *, anet_tensor *> build_delta_net_autoregressive(
                anet_tensor * q,
                anet_tensor * k,
                anet_tensor * v,
                anet_tensor * g,
                anet_tensor * b,
                anet_tensor * s,
                int           il);

    // use the anet_gated_delta_net fused operator (K=1; state has shape [S_v, S_v, H_v, n_seqs])
    std::pair<anet_tensor *, anet_tensor *> build_delta_net_fused(
                anet_tensor * q,
                anet_tensor * k,
                anet_tensor * v,
                anet_tensor * g,
                anet_tensor * b,
                anet_tensor * s,
                        int   il);

    // choose one of two implementations above based on the number of tokens
    std::pair<anet_tensor *, anet_tensor *> build_delta_net(
                anet_tensor * q,
                anet_tensor * k,
                anet_tensor * v,
                anet_tensor * g,
                anet_tensor * b,
                anet_tensor * s,
                        int   il);

    // read conv state from cache, concat with qkv_mixed, write back (single slot or per-token)
    // qkv_mixed: (qkv_dim, n_seq_tokens, n_seqs); returns conv_input: (kernel_size + n_seq_tokens - 1, channels, n_seqs)
    anet_tensor * build_conv_state(
            llm_graph_input_rs * inp,
            anet_tensor *        conv_states_all,
            anet_tensor *        qkv_mixed,
            int64_t              conv_kernel_size,
            int64_t              conv_channels,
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
};

struct llm_build_rwkv6_base : public llm_graph_context {
    const lm_model & model;

    llm_build_rwkv6_base(const lm_model & model, const llm_graph_params & params);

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
    const lm_model & model;

    llm_build_rwkv7_base(const lm_model & model, const llm_graph_params & params);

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
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_llama4 : public lm_model_base {
    lm_model_llama4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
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
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_talkie : public lm_model_base {
    lm_model_talkie(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_deci : public lm_model_base {
    lm_model_deci(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_baichuan : public lm_model_base {
    lm_model_baichuan(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_falcon : public lm_model_base {
    lm_model_falcon(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_grok : public lm_model_base {
    lm_model_grok(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_starcoder : public lm_model_base {
    lm_model_starcoder(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_refact : public lm_model_base {
    lm_model_refact(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_bert : public lm_model_base {
    lm_model_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_jina_bert_v2 : public lm_model_base {
    lm_model_jina_bert_v2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_jina_bert_v3 : public lm_model_base {
    lm_model_jina_bert_v3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_nomic_bert : public lm_model_base {
    lm_model_nomic_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_nomic_bert_moe : public lm_model_base {
    lm_model_nomic_bert_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_modern_bert : public lm_model_base {
    lm_model_modern_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_neo_bert : public lm_model_base {
    lm_model_neo_bert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_eurobert : public lm_model_base {
    lm_model_eurobert(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_bloom : public lm_model_base {
    lm_model_bloom(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_mpt : public lm_model_base {
    lm_model_mpt(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_stablelm : public lm_model_base {
    lm_model_stablelm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_mellum : public lm_model_base {
    lm_model_mellum(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_nanbeige : public lm_model_base {
    lm_model_nanbeige(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    int  n_loops = 1;
    int  n_layer_phys = 0;
    bool skip_loop_final_norm = false;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_qwen : public lm_model_base {
    lm_model_qwen(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen2 : public lm_model_base {
    lm_model_qwen2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_dream : public lm_model_base {
    lm_model_dream(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_llada : public lm_model_base {
    lm_model_llada(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_llada_moe : public lm_model_base {
    lm_model_llada_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_rnd1 : public lm_model_base {
    lm_model_rnd1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen2vl : public lm_model_base {
    lm_model_qwen2vl(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen2moe : public lm_model_base {
    lm_model_qwen2moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen3 : public lm_model_base {
    lm_model_qwen3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen3moe : public lm_model_base {
    lm_model_qwen3moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen3vl : public lm_model_base {
    lm_model_qwen3vl(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen3vlmoe : public lm_model_base {
    lm_model_qwen3vlmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_phi2 : public lm_model_base {
    lm_model_phi2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_phi3 : public lm_model_base {
    lm_model_phi3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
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
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_plamo2 : public lm_model_base {
    lm_model_plamo2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const lm_model & model, const llm_graph_params & params);
        private:
            anet_tensor * build_plamo2_mamba_layer(llm_graph_input_rs * inp, anet_tensor * cur, const lm_model & model, const lm_ubatch & ubatch, int il);
            anet_tensor * build_plamo2_attn_layer(llm_graph_input_attn_kv * inp, anet_tensor * inp_pos, anet_tensor * cur,
                                                    const lm_model & model, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_plamo3 : public lm_model_base {
    lm_model_plamo3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_gpt2 : public lm_model_base {
    lm_model_gpt2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_codeshell : public lm_model_base {
    lm_model_codeshell(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_orion : public lm_model_base {
    lm_model_orion(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_internlm2 : public lm_model_base {
    lm_model_internlm2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_minicpm3 : public lm_model_base {
    lm_model_minicpm3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_gemma : public lm_model_base {
    lm_model_gemma(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_gemma2 : public lm_model_base {
    lm_model_gemma2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_gemma3 : public lm_model_base {
    lm_model_gemma3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_gemma3n : public lm_model_base {
    lm_model_gemma3n(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        const lm_model & model;

        const int64_t n_embd_head;
        const int64_t n_embd_altup;
        const int64_t n_altup;
        const int     i_altup_act;
        const int     n_layer_sparsity = 10; // number of layers using activation sparsity
        const float   f_sparsity_std_mul = 1.6448533535003662f; // std_multiplier = normal_dist.icdf(0.95)

        graph(const lm_model & model, const llm_graph_params & params);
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

    struct graph : public llm_graph_context {
        const lm_model & model;

        const int64_t n_embd_per_layer;

        graph(const lm_model & model, const llm_graph_params & params);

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

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_gemma_embedding : public lm_model_base {
    lm_model_gemma_embedding(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_starcoder2 : public lm_model_base {
    lm_model_starcoder2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_mamba : public lm_model_base {
    lm_model_mamba(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const lm_model & model, const llm_graph_params & params);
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


struct lm_model_jamba : public lm_model_base {
    lm_model_jamba(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_xverse : public lm_model_base {
    lm_model_xverse(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_command_r : public lm_model_base {
    lm_model_command_r(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_cohere2 : public lm_model_base {
    lm_model_cohere2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_cohere2moe : public lm_model_base {
    lm_model_cohere2moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_dbrx : public lm_model_base {
    lm_model_dbrx(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_olmo : public lm_model_base {
    lm_model_olmo(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_olmo2 : public lm_model_base {
    lm_model_olmo2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_olmoe : public lm_model_base {
    lm_model_olmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_openelm : public lm_model_base {
    lm_model_openelm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_gptneox : public lm_model_base {
    lm_model_gptneox(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_arctic : public lm_model_base {
    lm_model_arctic(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_deepseek : public lm_model_base {
    lm_model_deepseek(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_deepseek2 : public lm_model_base {
    lm_model_deepseek2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_deepseek32 : public lm_model_base {
    lm_model_deepseek32(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_deepseek4 : public lm_model_base {
    lm_model_deepseek4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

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

        anet_tensor * build_hc_post(
                anet_tensor * x,
                anet_tensor * residual,
                anet_tensor * post,
                anet_tensor * comb,
                int il) const;

        anet_tensor * build_hc_head(
                anet_tensor * x,
                anet_tensor * hc_fn,
                anet_tensor * hc_scale,
                anet_tensor * hc_base) const;

        anet_tensor * build_attention(
                const lm_model & model,
                llm_graph_input_dsv4 * inp_dsv4,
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
                const lm_model & model,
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
                const lm_model & model,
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

        anet_tensor * build_hc_pre(
                anet_tensor * x,
                anet_tensor * weights,
                int il) const;

        anet_tensor * build_hc_sinkhorn(
                anet_tensor * comb,
                int il) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_deepseek2ocr : public lm_model_base {
    lm_model_deepseek2ocr(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    using graph = lm_model_deepseek2::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_glm_dsa : public lm_model_base {
    lm_model_glm_dsa(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_eagle3 : public lm_model_base {
    lm_model_eagle3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);

        anet_tensor * build_inp_embd_enc() const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_dflash : public lm_model_base {
    lm_model_dflash(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);

        anet_tensor * build_inp_embd_enc() const;
    };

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
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_glm4 : public lm_model_base {
    lm_model_glm4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_glm4_moe : public lm_model_base {
    lm_model_glm4_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_bitnet : public lm_model_base {
    lm_model_bitnet(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_t5 : public lm_model_base {
    lm_model_t5(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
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


struct lm_model_jais : public lm_model_base {
    lm_model_jais(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_jais2 : public lm_model_base {
    lm_model_jais2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_nemotron : public lm_model_base {
    lm_model_nemotron(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_nemotron_h : public lm_model_base {
    lm_model_nemotron_h(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const lm_model & model, const llm_graph_params & params);
        anet_tensor * build_ffn_layer(anet_tensor * cur, const lm_model & model, int il);
        anet_tensor * build_attention_layer(anet_tensor * cur, llm_graph_input_attn_kv * inp_attn,
            const lm_model & model, int64_t n_embd_head, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_nemotron_h_moe : public lm_model_nemotron_h {
    lm_model_nemotron_h_moe(const struct lm_model_params & params) : lm_model_nemotron_h(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_nemotron_h

    using graph = lm_model_nemotron_h::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_exaone : public lm_model_base {
    lm_model_exaone(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_exaone4 : public lm_model_base {
    lm_model_exaone4(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_exaone_moe : public lm_model_base {
    lm_model_exaone_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_rwkv6 : public lm_model_base {
    lm_model_rwkv6(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv6_base {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_rwkv6qwen2 : public lm_model_base {
    lm_model_rwkv6qwen2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv6_base {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_rwkv7 : public lm_model_base {
    lm_model_rwkv7(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv7_base {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_arwkv7 : public lm_model_base {
    lm_model_arwkv7(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_rwkv7_base {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_granite : public lm_model_base {
    lm_model_granite(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);

    private:
        anet_tensor * build_attention_layer(
                  anet_tensor             * cur,
                  anet_tensor             * inp_pos,
                  llm_graph_input_attn_kv * inp_attn,
            const lm_model             & model,
            const int64_t                 n_embd_head,
            const int                     il);

        anet_tensor * build_layer_ffn(
                  anet_tensor       * cur,
                  anet_tensor       * inpSA,
            const lm_model       & model,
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
        graph(const lm_model & model, const llm_graph_params & params);
        anet_tensor * build_layer_ffn(anet_tensor * cur, anet_tensor * inpSA, const lm_model & model, const int il);
        anet_tensor * build_attention_layer(anet_tensor * cur, anet_tensor * inp_pos, llm_graph_input_attn_kv * inp_attn,
            const lm_model & model,const int64_t n_embd_head, const int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_chameleon : public lm_model_base {
    lm_model_chameleon(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_wavtokenizer_dec : public lm_model_base {
    lm_model_wavtokenizer_dec(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_plm : public lm_model_base {
    lm_model_plm(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_bailingmoe : public lm_model_base {
    lm_model_bailingmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_bailingmoe2 : public lm_model_base {
    lm_model_bailingmoe2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_seed_oss : public lm_model_base {
    lm_model_seed_oss(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_dots1 : public lm_model_base {
    lm_model_dots1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_arcee : public lm_model_base {
    lm_model_arcee(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_afmoe : public lm_model_base {
    lm_model_afmoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_laguna : public lm_model_base {
    lm_model_laguna(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_ernie4_5 : public lm_model_base {
    lm_model_ernie4_5(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_ernie4_5_moe : public lm_model_ernie4_5 {
    lm_model_ernie4_5_moe(const struct lm_model_params & params) : lm_model_ernie4_5(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_ernie4_5

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_paddleocr : public lm_model_ernie4_5 {
    lm_model_paddleocr(const struct lm_model_params & params) : lm_model_ernie4_5(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_ernie4_5

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_hunyuan_moe : public lm_model_base {
    lm_model_hunyuan_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct lm_model_hy_v3 : public lm_model_base {
    lm_model_hy_v3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_hunyuan_vl : public lm_model_base {
    lm_model_hunyuan_vl(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_hunyuan_dense : public lm_model_hunyuan_vl {
    lm_model_hunyuan_dense(const struct lm_model_params & params) : lm_model_hunyuan_vl(params) {}
    // reuse load_arch_hparams and load_arch_tensors from lm_model_hunyuan_vl

    using graph = lm_model_hunyuan_vl::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_smollm3 : public lm_model_base {
    lm_model_smollm3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_openai_moe : public lm_model_base {
    lm_model_openai_moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_falcon_h1 : public lm_model_base {
    lm_model_falcon_h1(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_lfm2 : public lm_model_base {
    lm_model_lfm2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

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


struct lm_model_lfm3 : public lm_model_base {
    lm_model_lfm3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_smallthinker : public lm_model_base {
    lm_model_smallthinker(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_grovemoe : public lm_model_base {
    lm_model_grovemoe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_apertus : public lm_model_base {
    lm_model_apertus(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_minimax_m2 : public lm_model_base {
    lm_model_minimax_m2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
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
    msa_params msa_p;
    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);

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
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_pangu_embed : public lm_model_base {
    lm_model_pangu_embed(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen3next : public lm_model_base {
    lm_model_qwen3next(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_delta_net_base {
        graph(const lm_model & model, const llm_graph_params & params);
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

        const lm_model & model;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen35 : public lm_model_base {
    lm_model_qwen35(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_delta_net_base {
        graph(const lm_model & model, const llm_graph_params & params);
    private:
        anet_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                            int * sections,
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

        const lm_model & model;
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_qwen35moe : public lm_model_base {
    lm_model_qwen35moe(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_delta_net_base {
        graph(const lm_model & model, const llm_graph_params & params);
    private:
        anet_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    anet_tensor * cur,
                    anet_tensor * inp_pos,
                            int * sections,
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

        const lm_model & model;
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_mistral3 : public lm_model_base {
    lm_model_mistral3(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_mimo2 : public lm_model_base {
    lm_model_mimo2(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_kimi_linear : public lm_model_base {
    lm_model_kimi_linear(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_build_delta_net_base {
        graph(const lm_model & model, const llm_graph_params & params);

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

        const lm_model & model;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct lm_model_step35 : public lm_model_base {
    lm_model_step35(const struct lm_model_params & params) : lm_model_base(params) {}
    void load_arch_hparams(lm_model_loader & ml) override;
    void load_arch_tensors(lm_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const lm_model & model, const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const lm_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};
