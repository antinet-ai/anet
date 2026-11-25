/*
 * Build varlen metadata (seq_idx, chunk_indices, chunk_offsets, seq_chunk_cumsum)
 * required by the SSD Blackwell kernel compiled with has_varlen=True.
 *
 * For AnetEdgeLlm padded batched layout (each batch row = one sequence),
 * the metadata follows GDN-style auto-synthesis: when context_lengths == nullptr,
 * we synthesize uniform metadata where every batch has nchunks full chunks
 * (cl[b] == seq_len for all b).
 */
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace mamba
{

/// Build varlen metadata fully on-device (CUDA-graph-compatible -- no host sync).
/// The logical chunk upper bound is `batch * (ceil(seq_len / chunk_size) + maybe_unaligned_chunk)`;
/// trailing slack in chunk_indices is filled with sentinel -1 so the kernel's
/// `chunk_indices[physical_chunk+1]` lookup is safe up to the upper bound.
void buildSSDVarlenMetadata(int32_t* d_seq_idx, int32_t* d_chunk_indices, int32_t* d_chunk_offsets,
    int32_t* d_seq_chunk_cumsum, int32_t const* d_context_lengths, int32_t batch, int32_t seq_len, int32_t chunk_size,
    cudaStream_t stream);

/// Upper bound on the logical chunks of `numSeqs` packed sequences on `totalTokens` tokens: every physical chunk,
/// one extra split per sequence boundary inside a chunk, and one slot that keeps a -1 sentinel after the real entries.
inline int32_t ssdPackedLogicalChunkUpperBound(int32_t numSeqs, int32_t totalTokens, int32_t chunkSize)
{
    return (totalTokens + chunkSize - 1) / chunkSize + numSeqs;
}

/// Packed counterpart of buildSSDVarlenMetadata: sequence b owns tokens `[d_cu_seqlens[b], d_cu_seqlens[b + 1])` of
/// one flat axis of `total_tokens` tokens. `total_slots` must be at least
/// `ssdPackedLogicalChunkUpperBound(num_seqs, total_tokens, chunk_size)`; offsets are clamped to the token axis and
/// writes stay within `total_slots`. Single-block kernel: `num_seqs <= 1024`.
void buildSSDPackedVarlenMetadata(int32_t* d_seq_idx, int32_t* d_chunk_indices, int32_t* d_chunk_offsets,
    int32_t* d_seq_chunk_cumsum, int32_t const* d_cu_seqlens, int32_t num_seqs, int32_t total_tokens,
    int32_t chunk_size, int32_t total_slots, cudaStream_t stream);

/// Fill `d_valid_lens[b]` with the length of packed sequence b, clamped to the token axis like the chunk metadata.
void fillValidLensFromCuSeqlens(
    int32_t* d_valid_lens, int32_t const* d_cu_seqlens, int32_t num_seqs, int32_t total_tokens, cudaStream_t stream);

/// Fill `d_valid_lens[0..batch)` with uniform `seq_len` value.
/// Used by the runner when caller's `context_lengths` is null (uniform batch);
/// the kernel's padded_mode end-of-seq clamp still requires a valid_lens tensor.
void fillUniformValidLens(int32_t* d_valid_lens, int32_t batch, int32_t seq_len, cudaStream_t stream);

} // namespace mamba
} // namespace anet_edge_llm
