#ifndef ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_SCRATCH_BUF_MGR_H_
#define ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_SCRATCH_BUF_MGR_H_

#include "mli_api.h"  // NOLINT
#include "mli_interface.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace ops {
namespace micro {

/**
 * @brief Function to allocate scratch buffers for the convolution tensors
 *
 * @detail This function will update the data pointers in the 4 tensors with
 * pointers to scratch buffers in fast local memory.
 *
 * @param context   [I] pointer to AnetRuntime context (needed for error handling)
 * @param in        [IO] pointer to the input tensor
 * @param weights   [IO] pointer to the weights tensor
 * @param bias      [IO] pointer to the bias tensor
 * @param output    [IO] pointer to the output tensor
 *
 * @return Antinet runtime status code
 */
AnetRuntimeStatus get_arc_scratch_buffer_for_conv_tensors(
    AnetRuntimeContext* context, MliTensorInterface* in, MliTensorInterface* weights,
    MliTensorInterface* bias, MliTensorInterface* out);

/**
 * @brief Function to allocate scratch buffers for pooling kernels with only
 * input and output buffers
 *
 * @detail This function will update the data pointers in the 2 tensors with
 * pointers to scratch buffers in fast local memory.
 *
 * @param context   [I] pointer to AnetRuntime context (needed for error handling)
 * @param in        [IO] pointer to the input tensor
 * @param output    [IO] pointer to the output tensor
 *
 * @return Antinet runtime status code
 */
AnetRuntimeStatus get_arc_scratch_buffer_for_pooling_tensors(
    AnetRuntimeContext* context, MliTensorInterface* in, MliTensorInterface* out);

/**
 * @brief Function to allocate scratch buffers for the fully connect tensors
 *
 * @detail This function will update the data pointers in the 4 tensors with
 * pointers to scratch buffers in fast local memory.
 *
 * @param context   [I] pointer to AnetRuntime context (needed for error handling)
 * @param in        [IO] pointer to the input tensor
 * @param weights   [IO] pointer to the weights tensor
 * @param bias      [IO] pointer to the bias tensor
 * @param output    [IO] pointer to the output tensor
 *
 * @return Antinet runtime status code
 */
AnetRuntimeStatus get_arc_scratch_buffer_for_fully_connect_tensors(
    AnetRuntimeContext* context, MliTensorInterface* in, MliTensorInterface* weights,
    MliTensorInterface* bias, MliTensorInterface* out);

/**
 * @brief Function to allocate scratch buffers for the eltwise function tensors
 *
 * @detail This function will update the data pointers in the 3 tensors with
 * pointers to scratch buffers in fast local memory.
 *
 * @param context   [I] pointer to AnetRuntime context (needed for error handling)
 * @param in1       [IO] pointer to the first input tensor
 * @param in2       [IO] pointer to the second input tensor
 * @param output    [IO] pointer to the output tensor
 *
 * @return Antinet runtime status code
 */
AnetRuntimeStatus get_arc_scratch_buffer_for_eltwise_tensors(
    AnetRuntimeContext* context, MliTensorInterface* in1, MliTensorInterface* in2,
    MliTensorInterface* out);

/**
 * @brief Function to calculate slice size for io tensors
 *
 * @detail This function will calculate the slice size in the height dimension
 * for input and output tensors. it takes into account the kernel size and the
 * padding. the function will look at the capacity filed in the in and out
 * tensor to determine the available buffersize.
 *
 * @param in                [I] pointer to the input tensor
 * @param out               [I] pointer to the output tensor
 * @param kernelHeight      [I] size of the kernel in height dimension
 * @param strideHeight      [I] input stride in height dimension
 * @param padding_top       [I] number of lines with zeros at the top
 * @param padding_bot       [I] number of lines with zeros at the bottom
 * @param inSliceHeight     [O] slice size in height dimension for the input
 * tensor
 * @param outSliceHeight    [O] slice size in height dimension for the output
 * tensor
 *
 * @return Antinet runtime status code
 */
AnetRuntimeStatus arc_scratch_buffer_calc_slice_size_io(
    const MliTensorInterface* in, const MliTensorInterface* out,
    const int kernelHeight, const int strideHeight, const int padding_top,
    const int padding_bot, int* in_slice_height, int* out_slice_height);

/**
 * @brief Function to calculate slice size for weight slicing
 *
 * @detail This function will calculate the slice size in the output channel
 * dimension for weight and bias tensors. the function will look at the capacity
 * filed in the weights and bias tensor to determine the available buffersize.
 *
 * @param weights               [I] pointer to the input tensor
 * @param bias                  [I] pointer to the output tensor
 * @param weightOutChDimension  [I] dimension of the output channels in the
 * weights tensor
 * @param sliceChannels         [O] slice size in output channel dimension
 *
 * @return Antinet runtime status code
 */
AnetRuntimeStatus arc_scratch_buffer_calc_slice_size_weights(
    const MliTensorInterface* weights, const MliTensorInterface* bias,
    const int weight_out_ch_dimension, int* slice_channels);

}  // namespace micro
}  // namespace ops
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_SCRATCH_BUF_MGR_H_
