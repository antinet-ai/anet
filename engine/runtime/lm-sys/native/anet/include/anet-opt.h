// This file contains functionality for training models using ANET.
// It is not strictly needed vs. just vanilla ANET but it provides a more high-level interface for common needs such as datasets.
// At the bottom of this file especially there are relatively high-level functions that are suitable use or adaptation in user code.
//

#pragma once

#include "anet.h"
#include "anet-backend.h"

#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

    struct anet_opt_dataset;
    struct anet_opt_context;
    struct anet_opt_result;

    typedef struct anet_opt_dataset * anet_opt_dataset_t;
    typedef struct anet_opt_context * anet_opt_context_t;
    typedef struct anet_opt_result  * anet_opt_result_t;

    // ====== Loss ======

    // built-in loss types, i.e. the built-in quantities minimized by the optimizer
    // custom loss types can be defined via mean or sum which simply reduce the outputs for all datapoints to a single value
    enum anet_opt_loss_type {
        ANET_OPT_LOSS_TYPE_MEAN,
        ANET_OPT_LOSS_TYPE_SUM,
        ANET_OPT_LOSS_TYPE_CROSS_ENTROPY,
        ANET_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR,
    };

    // ====== Dataset ======

    ANET_API anet_opt_dataset_t anet_opt_dataset_init(
            enum anet_type type_data,    // the type for the internal data tensor
            enum anet_type type_label,   // the type for the internal labels tensor
            int64_t        ne_datapoint, // number of elements per datapoint
            int64_t        ne_label,     // number of elements per label
            int64_t        ndata,        // total number of datapoints/labels
            int64_t        ndata_shard); // number of datapoints/labels per shard (unit at which the dataset is shuffled/copied)
    ANET_API void anet_opt_dataset_free(anet_opt_dataset_t dataset);

    // get underlying tensors that store the data
    ANET_API int64_t              anet_opt_dataset_ndata (anet_opt_dataset_t dataset);
    ANET_API struct anet_tensor * anet_opt_dataset_data  (anet_opt_dataset_t dataset); // shape = [ne_datapoint, ndata]
    ANET_API struct anet_tensor * anet_opt_dataset_labels(anet_opt_dataset_t dataset); // shape = [nd_label,     ndata]

    // shuffle idata first datapoints from dataset with RNG from opt_ctx, shuffle all datapoints if idata is negative
    ANET_API void anet_opt_dataset_shuffle(anet_opt_context_t opt_ctx, anet_opt_dataset_t dataset, int64_t idata);

    // get batch at position ibatch from dataset and copy the data to data_batch and labels_batch
    ANET_API void anet_opt_dataset_get_batch(
            anet_opt_dataset_t   dataset,
            struct anet_tensor * data_batch,   // shape = [ne_datapoint, ndata_batch]
            struct anet_tensor * labels_batch, // shape = [ne_label,     ndata_batch]
            int64_t              ibatch);
    ANET_API void anet_opt_dataset_get_batch_host(
            anet_opt_dataset_t   dataset,
            void               * data_batch,
            size_t               nb_data_batch,
            void               * labels_batch,
            int64_t              ibatch);

    // ====== Model / Context ======

    enum anet_opt_build_type {
        ANET_OPT_BUILD_TYPE_FORWARD = 10,
        ANET_OPT_BUILD_TYPE_GRAD    = 20,
        ANET_OPT_BUILD_TYPE_OPT     = 30,
    };

    enum anet_opt_optimizer_type {
        ANET_OPT_OPTIMIZER_TYPE_ADAMW,
        ANET_OPT_OPTIMIZER_TYPE_SGD,

        ANET_OPT_OPTIMIZER_TYPE_COUNT
    };

    // parameters that control which optimizer is used and how said optimizer tries to find the minimal loss
    struct anet_opt_optimizer_params {
        struct {
            float alpha; // learning rate
            float beta1; // first AdamW momentum
            float beta2; // second AdamW momentum
            float eps;   // epsilon for numerical stability
            float wd;    // weight decay - 0.0f to disable
        } adamw;
        struct {
            float alpha; // learning rate
            float wd;    // weight decay
        } sgd;
    };

    // callback to calculate optimizer parameters prior to a backward pass
    // userdata can be used to pass arbitrary data
    typedef struct anet_opt_optimizer_params (*anet_opt_get_optimizer_params)(void * userdata);

    // returns the default optimizer params (constant, hard-coded values)
    // userdata is not used
    ANET_API struct anet_opt_optimizer_params anet_opt_get_default_optimizer_params(void * userdata);

    // casts userdata to anet_opt_optimizer_params and returns it
    ANET_API struct anet_opt_optimizer_params anet_opt_get_constant_optimizer_params(void * userdata);

    // parameters for initializing a new optimization context
    struct anet_opt_params {
        anet_backend_sched_t backend_sched; // defines which backends are used to construct the compute graphs

        // by default the forward graph needs to be reconstructed for each eval
        // if ctx_compute, inputs, and outputs are set the graphs are instead allocated statically
        struct anet_context * ctx_compute;
        struct anet_tensor  * inputs;
        struct anet_tensor  * outputs;

        enum anet_opt_loss_type  loss_type;
        enum anet_opt_build_type build_type;

        int32_t opt_period; // after how many gradient accumulation steps an optimizer step should be done

        anet_opt_get_optimizer_params get_opt_pars;    // callback for calculating optimizer parameters
        void *                        get_opt_pars_ud; // userdata for calculating optimizer parameters

        // only ANET_OPT_OPTIMIZER_TYPE_ADAMW needs m, v momenta per parameter tensor
        enum anet_opt_optimizer_type optimizer;
    };

    // get parameters for an optimization context with defaults set where possible
    // parameters for which no sensible defaults exist are supplied as arguments to this function
    ANET_API struct anet_opt_params anet_opt_default_params(
            anet_backend_sched_t    backend_sched,
            enum anet_opt_loss_type loss_type);

    ANET_API anet_opt_context_t anet_opt_init(struct anet_opt_params params);
    ANET_API void anet_opt_free(anet_opt_context_t opt_ctx);

    // set gradients to zero, initialize loss, and optionally reset the optimizer
    ANET_API void anet_opt_reset(anet_opt_context_t opt_ctx, bool optimizer);

    ANET_API bool anet_opt_static_graphs(anet_opt_context_t opt_ctx); // whether the graphs are allocated_statically

    // get underlying tensors that store data
    // if not using static graphs these pointers become invalid with the next call to anet_opt_alloc
    ANET_API struct anet_tensor * anet_opt_inputs(  anet_opt_context_t opt_ctx); // forward graph input tensor
    ANET_API struct anet_tensor * anet_opt_outputs( anet_opt_context_t opt_ctx); // forward graph output tensor
    ANET_API struct anet_tensor * anet_opt_labels(  anet_opt_context_t opt_ctx); // labels to compare outputs against
    ANET_API struct anet_tensor * anet_opt_loss(    anet_opt_context_t opt_ctx); // scalar tensor that contains the loss
    ANET_API struct anet_tensor * anet_opt_pred(    anet_opt_context_t opt_ctx); // predictions made by outputs
    ANET_API struct anet_tensor * anet_opt_ncorrect(anet_opt_context_t opt_ctx); // number of matching predictions between outputs and labels

    // get the gradient accumulator for a node from the forward graph
    ANET_API struct anet_tensor * anet_opt_grad_acc(anet_opt_context_t opt_ctx, struct anet_tensor * node);

    ANET_API enum anet_opt_optimizer_type anet_opt_context_optimizer_type(anet_opt_context_t); //TODO consistent naming scheme

    ANET_API const char * anet_opt_optimizer_name(enum anet_opt_optimizer_type);

    // ====== Optimization Result ======

    ANET_API anet_opt_result_t anet_opt_result_init(void);
    ANET_API void anet_opt_result_free(anet_opt_result_t result);
    ANET_API void anet_opt_result_reset(anet_opt_result_t result);

    // get data from result, uncertainties are optional and can be ignored by passing NULL
    ANET_API void anet_opt_result_ndata(   anet_opt_result_t result, int64_t * ndata);                  // writes 1 value, number of datapoints
    ANET_API void anet_opt_result_loss(    anet_opt_result_t result, double  * loss,     double * unc); // writes 1 value
    ANET_API void anet_opt_result_pred(    anet_opt_result_t result, int32_t * pred);                   // writes ndata values
    ANET_API void anet_opt_result_accuracy(anet_opt_result_t result, double  * accuracy, double * unc); // writes 1 value

    // ====== Computation ======

    // if not using static graphs, this function must be called prior to anet_opt_alloc
    ANET_API void anet_opt_prepare_alloc(
        anet_opt_context_t    opt_ctx,
        struct anet_context * ctx_compute,
        struct anet_cgraph  * gf,
        struct anet_tensor  * inputs,
        struct anet_tensor  * outputs);

    // allocate the next graph for evaluation, either forward or forward + backward
    // must be called exactly once prior to calling anet_opt_eval
    ANET_API void anet_opt_alloc(anet_opt_context_t opt_ctx, bool backward);

    // do forward pass, increment result if not NULL, do backward pass if allocated
    ANET_API void anet_opt_eval(anet_opt_context_t opt_ctx, anet_opt_result_t result);

    // ############################################################################
    // ## The high-level functions start here. They do not depend on any private ##
    // ## functions or structs and can be copied to and adapted for user code.   ##
    // ############################################################################

    // ====== Intended Usage ======
    //
    // 1. Select the appropriate loss for your problem.
    // 2. Create a dataset and set the data for the "data" tensor. Also set the "labels" tensor if your loss needs them.
    //    Setting the shard size to 1 will be fine, it's the granularity with which data is shuffled/loaded (bigger values are faster).
    // 3. Create a ANET graph for your model with no_alloc == true. Use two separate contexts for the tensors.
    //    The first context should contain the model parameters and inputs and be allocated statically in user code.
    //    The second context should contain all other tensors and will be (re)allocated automatically.
    //    Due to this automated allocation the data of the second context is not defined when accessed in user code.
    //    Note that the second dimension of the inputs/outputs are interpreted as the number of datapoints in those tensors.
    // 4. Call anet_opt_fit. If you need more control you can use anet_opt_epoch instead.

    // signature for a callback while evaluating opt_ctx on dataset, called after an evaluation
    typedef void (*anet_opt_epoch_callback)(
            bool               train,       // true after training evaluation, false after validation evaluation
            anet_opt_context_t opt_ctx,
            anet_opt_dataset_t dataset,
            anet_opt_result_t  result,      // result associated with the dataset subsection
            int64_t            ibatch,      // number of batches that have been evaluated so far
            int64_t            ibatch_max,  // total number of batches in this dataset subsection
            int64_t            t_start_us); // time at which the evaluation on the dataset subsection was started

    // do training on front of dataset, do evaluation only on back of dataset
    ANET_API void anet_opt_epoch(
            anet_opt_context_t      opt_ctx,
            anet_opt_dataset_t      dataset,
            anet_opt_result_t       result_train,   // result to increment during training, ignored if NULL
            anet_opt_result_t       result_eval,    // result to increment during evaluation, ignored if NULL
            int64_t                 idata_split,    // data index at which to split training and evaluation
            anet_opt_epoch_callback callback_train,
            anet_opt_epoch_callback callback_eval);

    // callback that prints a progress bar on stderr
    ANET_API void anet_opt_epoch_callback_progress_bar(
            bool               train,
            anet_opt_context_t opt_ctx,
            anet_opt_dataset_t dataset,
            anet_opt_result_t  result,
            int64_t            ibatch,
            int64_t            ibatch_max,
            int64_t            t_start_us);

    // fit model defined by inputs and outputs to dataset
    ANET_API void anet_opt_fit(
            anet_backend_sched_t            backend_sched,  // backend scheduler for constructing the compute graphs
            struct anet_context           * ctx_compute,    // context with temporarily allocated tensors to calculate the outputs
            struct anet_tensor            * inputs,         // input tensor with shape [ne_datapoint, ndata_batch]
            struct anet_tensor            * outputs,        // output tensor, must have shape [ne_label, ndata_batch] if labels are used
            anet_opt_dataset_t              dataset,        // dataset with data and optionally also labels
            enum anet_opt_loss_type         loss_type,      // loss to minimize
            enum anet_opt_optimizer_type    optimizer,      // sgd or adamw
            anet_opt_get_optimizer_params   get_opt_pars,   // callback to get optimizer params, userdata is pointer to epoch (of type int64_t)
            int64_t                         nepoch,         // how many times the dataset should be iterated over
            int64_t                         nbatch_logical, // datapoints optimizer step, must be a multiple of ndata_batch in inputs/outputs
            float                           val_split,      // fraction of the dataset to use for validation, must be in [0.0f, 1.0f)
            bool                            silent);        // whether or not info prints to stderr should be suppressed


#ifdef  __cplusplus
}
#endif
