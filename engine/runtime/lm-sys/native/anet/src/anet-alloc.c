#include "anet-alloc.h"
#include "anet-backend-impl.h"
#include "anet.h"
#include "anet-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define ANET_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) ANET_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool anet_op_can_inplace(enum anet_op op) {
    switch (op) {
        case ANET_OP_FILL:
        case ANET_OP_SCALE:
        case ANET_OP_ADD:
        case ANET_OP_ADD_ID:
        case ANET_OP_SUB:
        case ANET_OP_MUL:
        case ANET_OP_DIV:
        case ANET_OP_SQR:
        case ANET_OP_SQRT:
        case ANET_OP_LOG:
        case ANET_OP_UNARY:
        case ANET_OP_GLU:
        case ANET_OP_ROPE:
        case ANET_OP_ROPE_BACK:
        case ANET_OP_SILU_BACK:
        case ANET_OP_SIGMOID_BACK:
        case ANET_OP_RMS_NORM:
        case ANET_OP_RMS_NORM_BACK:
        case ANET_OP_CLAMP:
        case ANET_OP_SOFT_MAX:
        case ANET_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct anet_tallocr anet_tallocr_new(anet_backend_buffer_t buffer) {
    void * base = anet_backend_buffer_get_base(buffer);
    size_t align = anet_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct anet_tallocr talloc = (struct anet_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum anet_status anet_tallocr_alloc(struct anet_tallocr * talloc, struct anet_tensor * tensor) {
    size_t size = anet_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = ANET_PAD(size, talloc->alignment);

    if (talloc->offset + size > anet_backend_buffer_get_size(talloc->buffer)) {
        ANET_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, anet_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        ANET_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)anet_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return anet_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define ANET_VBUFFER_MAX_CHUNKS 16

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address ANET_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool anet_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct anet_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[ANET_VBUFFER_MAX_CHUNKS];
    int n_chunks;

#ifdef ANET_ALLOCATOR_DEBUG
    struct {
        const struct anet_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void anet_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    ANET_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void anet_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int anet_dyn_tallocr_new_chunk(struct anet_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= ANET_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == ANET_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef ANET_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct anet_dyn_tallocr * alloc, struct buffer_address addr, const struct anet_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    ANET_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct anet_dyn_tallocr * alloc, struct buffer_address addr, const struct anet_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    ANET_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address anet_dyn_tallocr_alloc(struct anet_dyn_tallocr * alloc, size_t size, const struct anet_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = anet_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        ANET_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        ANET_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        anet_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef ANET_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (anet_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct anet_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        ANET_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                ANET_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + anet_nbytes(alloc->allocated_tensors[i].tensor),
                    anet_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        ANET_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    return addr;

    ANET_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void anet_dyn_tallocr_free_bytes(struct anet_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    // a zero-size alloc takes no space; an empty block inserted inside a free block would stop it from merging with its neighbours
    if (size == 0) {
        return;
    }

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    anet_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    anet_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    anet_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void anet_dyn_tallocr_reset(struct anet_dyn_tallocr * alloc) {
    for (int i = 0; i < ANET_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;

#ifdef ANET_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct anet_dyn_tallocr * anet_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct anet_dyn_tallocr * alloc = (struct anet_dyn_tallocr *)malloc(sizeof(struct anet_dyn_tallocr));

    *alloc = (struct anet_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
#ifdef ANET_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    anet_dyn_tallocr_reset(alloc);

    return alloc;
}

static void anet_dyn_tallocr_free(struct anet_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t anet_dyn_tallocr_max_size(struct anet_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    anet_backend_buffer_t chunks[ANET_VBUFFER_MAX_CHUNKS];
};

static void anet_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < ANET_VBUFFER_MAX_CHUNKS; ++i) {
        anet_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t anet_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? anet_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t anet_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < ANET_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += anet_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

// with min_sizes, every chunk n is at least min_sizes[n] bytes
static struct vbuffer * anet_vbuffer_alloc(anet_backend_buffer_type_t buft, const struct anet_dyn_tallocr * talloc, const size_t * min_sizes, enum anet_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < ANET_VBUFFER_MAX_CHUNKS; n++) {
        size_t chunk_size = n < talloc->n_chunks ? talloc->chunks[n]->max_size : 0;
        if (min_sizes != NULL && min_sizes[n] > chunk_size) {
            chunk_size = min_sizes[n];
        }
        if (n >= talloc->n_chunks && chunk_size == 0) {
            break;
        }
        buf->chunks[n] = anet_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            anet_vbuffer_free(buf);
            return NULL;
        }
        anet_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

static void anet_vbuffer_tensor_alloc(struct vbuffer * buf, struct anet_tensor * tensor, struct buffer_address buf_addr) {
    void * base = anet_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    anet_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void anet_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < ANET_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        anet_backend_buffer_reset(buf->chunks[i]);
    }
}

// true if a reset frees state of the tensors in the buffer (e.g. tensor extras)
static bool anet_vbuffer_has_reset(struct vbuffer * buf) {
    return buf->chunks[0] != NULL && buf->chunks[0]->iface.reset != NULL;
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[ANET_MAX_SRC];
};

// the compute buffers of an allocator and of its children, see anet_gallocr_new_child
struct anet_gallocr_buf_pool {
    int n_users; // the allocators that use the buffers
    struct vbuffer ** buffers; // [n_buffers]
    int n_buffers;
    uint64_t gen; // incremented when an allocator reallocates a buffer, or resets a buffer whose reset frees tensor state
    size_t (*measured)[ANET_VBUFFER_MAX_CHUNKS]; // [n_buffers], the largest chunks of all graphs measured with anet_gallocr_reserve_n_size
};

struct anet_gallocr {
    anet_backend_buffer_type_t * bufts; // [n_buffers]
    struct anet_gallocr_buf_pool * pool;
    struct vbuffer ** buffers; // [n_buffers], pool->buffers
    uint64_t alloc_gen; // pool->gen at the last anet_gallocr_alloc_graph, UINT64_MAX if none
    struct anet_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct anet_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct node_alloc * node_allocs; // [n_nodes]
    int n_nodes;

    struct leaf_alloc * leaf_allocs; // [n_leafs]
    int n_leafs;
};

static struct anet_gallocr_buf_pool * anet_gallocr_buf_pool_new(int n_bufs) {
    struct anet_gallocr_buf_pool * pool = (struct anet_gallocr_buf_pool *)calloc(1, sizeof(struct anet_gallocr_buf_pool));
    ANET_ASSERT(pool != NULL);

    pool->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    ANET_ASSERT(pool->buffers != NULL);

    pool->measured = calloc(n_bufs, sizeof(*pool->measured));
    ANET_ASSERT(pool->measured != NULL);

    pool->n_buffers = n_bufs;
    pool->n_users   = 1;

    return pool;
}

static void anet_gallocr_buf_pool_release(struct anet_gallocr_buf_pool * pool) {
    if (--pool->n_users > 0) {
        return;
    }
    for (int i = 0; i < pool->n_buffers; i++) {
        // skip if already freed
        bool freed = false;
        for (int j = 0; j < i; j++) {
            if (pool->buffers[j] == pool->buffers[i]) {
                freed = true;
                break;
            }
        }
        if (!freed) {
            anet_vbuffer_free(pool->buffers[i]);
        }
    }
    free(pool->buffers);
    free(pool->measured);
    free(pool);
}

anet_gallocr_t anet_gallocr_new_n(anet_backend_buffer_type_t * bufts, int n_bufs) {
    anet_gallocr_t galloc = (anet_gallocr_t)calloc(1, sizeof(struct anet_gallocr));
    ANET_ASSERT(galloc != NULL);

    galloc->bufts = calloc(n_bufs, sizeof(anet_backend_buffer_type_t));
    ANET_ASSERT(galloc->bufts != NULL);

    galloc->pool = anet_gallocr_buf_pool_new(n_bufs);
    galloc->buffers = galloc->pool->buffers;
    galloc->alloc_gen = UINT64_MAX;

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct anet_dyn_tallocr *));
    ANET_ASSERT(galloc->buf_tallocs != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = anet_backend_buft_get_alignment(bufts[i]);
            size_t max_size = anet_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = anet_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

anet_gallocr_t anet_gallocr_new(anet_backend_buffer_type_t buft) {
    return anet_gallocr_new_n(&buft, 1);
}

anet_gallocr_t anet_gallocr_new_child(anet_gallocr_t parent) {
    anet_gallocr_t galloc = anet_gallocr_new_n(parent->bufts, parent->n_buffers);

    anet_gallocr_buf_pool_release(galloc->pool);

    galloc->pool = parent->pool;
    galloc->pool->n_users++;
    galloc->buffers = galloc->pool->buffers;

    return galloc;
}

bool anet_gallocr_buf_pool_shared(anet_gallocr_t galloc) {
    return galloc->pool->n_users > 1;
}

bool anet_gallocr_can_reuse(anet_gallocr_t galloc) {
    return galloc->alloc_gen == galloc->pool->gen;
}

void anet_gallocr_free(anet_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    if (galloc->pool != NULL) {
        anet_gallocr_buf_pool_release(galloc->pool);
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                anet_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    anet_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    free(galloc->bufts);
    free(galloc->buf_tallocs);
    free(galloc->node_allocs);
    free(galloc->leaf_allocs);
    free(galloc);
}

typedef struct anet_gallocr * anet_gallocr_t;

static struct hash_node * anet_gallocr_hash_get(anet_gallocr_t galloc, struct anet_tensor * t) {
    size_t i = anet_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool anet_gallocr_is_own(anet_gallocr_t galloc, struct anet_tensor * t) {
    return anet_gallocr_hash_get(galloc, t)->allocated;
}

static bool anet_gallocr_is_allocated(anet_gallocr_t galloc, struct anet_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || anet_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// free the extra space at the end if the new tensor is smaller
static void anet_gallocr_free_extra_space(anet_gallocr_t galloc, struct anet_tensor * node, struct anet_tensor * parent) {
    struct hash_node * hn = anet_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = anet_gallocr_hash_get(galloc, parent);

    size_t parent_size = anet_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = anet_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

    ANET_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct anet_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        anet_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void anet_gallocr_allocate_node(anet_gallocr_t galloc, struct anet_tensor * node, int buffer_id) {
    ANET_ASSERT(buffer_id >= 0);
    struct hash_node * hn = anet_gallocr_hash_get(galloc, node);

    if (!anet_gallocr_is_allocated(galloc, node) && !anet_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (anet_op_can_inplace(node->op)) {
            for (int i = 0; i < ANET_MAX_SRC; i++) {
                struct anet_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!anet_gallocr_is_own(galloc, parent->view_src ? parent->view_src : parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & ANET_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & ANET_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!anet_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = anet_gallocr_hash_get(galloc, parent);
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (anet_impl_is_view(parent)) {
                        struct anet_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = anet_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && parent->view_offs == 0) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            hn->buffer_id = view_src_hn->buffer_id;
                            hn->addr = view_src_hn->addr;
                            view_src_hn->allocated = false; // avoid freeing the parent
                            anet_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        p_hn->allocated = false; // avoid freeing the parent
                        anet_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct anet_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        anet_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = anet_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = anet_dyn_tallocr_alloc(alloc, size, node);
    }
}

static void anet_gallocr_free_node(anet_gallocr_t galloc, struct anet_tensor * node) {
    // graph outputs are never freed
    if (node->flags & ANET_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = anet_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct anet_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    anet_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = anet_backend_buft_get_alloc_size(buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef ANET_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    anet_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static void anet_gallocr_alloc_graph_impl(anet_gallocr_t galloc, struct anet_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    anet_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct anet_tensor * leaf = graph->leafs[i];
        anet_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct anet_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // ANET_OP_NONE does not appear normally in the graph nodes, but is used by anet-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (anet_impl_is_view(node) && node->op != ANET_OP_NONE) {
            struct anet_tensor * view_src = node->view_src;
            anet_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & ANET_TENSOR_FLAG_INPUT) {
            anet_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < ANET_MAX_SRC; j++) {
            struct anet_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            anet_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & ANET_TENSOR_FLAG_INPUT) {
                anet_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct anet_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < ANET_MAX_SRC; j++) {
            struct anet_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            anet_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        anet_gallocr_allocate_node(galloc, node, buffer_id);

        AT_PRINTF("exec: %s (%s) <= ", anet_op_desc(node), node->name);
        for (int j = 0; j < ANET_MAX_SRC; j++) {
            struct anet_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < ANET_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < ANET_MAX_SRC; j++) {
            struct anet_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = anet_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (anet_impl_is_view(parent)) {
                    struct anet_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = anet_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        anet_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    anet_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }
}

static bool anet_gallocr_reserve_n_impl(
        anet_gallocr_t galloc, struct anet_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        anet_hash_set_free(&galloc->hash_set);
        galloc->hash_set = anet_hash_set_new(min_hash_size);
        ANET_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        ANET_ASSERT(galloc->hash_values != NULL);
    }

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        anet_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table
    anet_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    // set the node_allocs from the hash table
    if (galloc->n_nodes < graph->n_nodes) {
        free(galloc->node_allocs);
        galloc->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
        ANET_ASSERT(galloc->node_allocs != NULL);
    }
    galloc->n_nodes = graph->n_nodes;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct anet_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = ANET_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = anet_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = anet_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < ANET_MAX_SRC; j++) {
            struct anet_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = ANET_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = anet_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = anet_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    if (galloc->n_leafs < graph->n_leafs) {
        free(galloc->leaf_allocs);
        galloc->leaf_allocs = calloc(graph->n_leafs, sizeof(galloc->leaf_allocs[0]));
        ANET_ASSERT(galloc->leaf_allocs != NULL);
    }
    galloc->n_leafs = graph->n_leafs;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct anet_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = anet_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            galloc->leaf_allocs[i].leaf.buffer_id = -1;
            galloc->leaf_allocs[i].leaf.addr = ANET_BUFFER_ADDRESS_INVALID;
            galloc->leaf_allocs[i].leaf.size_max = 0;
        } else {
            galloc->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            galloc->leaf_allocs[i].leaf.addr = hn->addr;
            galloc->leaf_allocs[i].leaf.size_max = anet_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }

    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        bool realloc = galloc->buffers[i] == NULL;
        size_t new_size = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            size_t cur_chunk_size = galloc->buffers[i] ? anet_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
            size_t new_chunk_size = anet_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            new_size += new_chunk_size;
            if (new_chunk_size > cur_chunk_size) {
                realloc = true;
            }
        }
        const bool shared = anet_gallocr_buf_pool_shared(galloc);
        if (realloc && shared && no_alloc) {
            // only measuring, keep the buffer of the other allocators
            realloc = false;
        }
        if (realloc) {
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? anet_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    ANET_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, anet_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            // a shared buffer keeps the size of every chunk, the other allocators may need it
            // free the old buffer first, so that growing it does not need room for both
            size_t prev_sizes[ANET_VBUFFER_MAX_CHUNKS] = { 0 };
            if (shared && galloc->buffers[i] != NULL) {
                for (int c = 0; c < ANET_VBUFFER_MAX_CHUNKS; c++) {
                    prev_sizes[c] = anet_vbuffer_chunk_size(galloc->buffers[i], c);
                }
            }
            anet_vbuffer_free(galloc->buffers[i]);
            galloc->buffers[i] = NULL;
            // the tensors allocated in the old buffer are no longer valid
            galloc->pool->gen++;
            if (!no_alloc) {
                galloc->buffers[i] = anet_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], shared ? prev_sizes : NULL, ANET_BACKEND_BUFFER_USAGE_COMPUTE);
                if (galloc->buffers[i] == NULL) {
                    ANET_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, anet_backend_buft_name(galloc->bufts[i]), new_size);
                    return false;
                }
            }
        }
    }

    return true;
}

// a buffer type that is used multiple times has one buffer, which counts for its first use alone
static bool anet_gallocr_is_repeated_buffer(anet_gallocr_t galloc, int buffer_id) {
    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buf_tallocs[i] == galloc->buf_tallocs[buffer_id]) {
            return true;
        }
    }
    return false;
}

void anet_gallocr_reserve_n_size(
        anet_gallocr_t galloc, struct anet_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    ANET_ASSERT(anet_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        if (anet_gallocr_is_repeated_buffer(galloc, i)) {
            continue;
        }
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            const size_t chunk_size = galloc->buf_tallocs[i]->chunks[c]->max_size;
            sizes[i] += chunk_size;
            if (galloc->pool->measured[i][c] < chunk_size) {
                galloc->pool->measured[i][c] = chunk_size;
            }
        }
    }
}

size_t anet_gallocr_get_host_size(anet_gallocr_t galloc) {
    size_t size = sizeof(struct anet_gallocr);
    size += galloc->hash_set.size * (sizeof(struct anet_tensor *) + sizeof(struct hash_node));
    size += anet_bitset_size(galloc->hash_set.size) * sizeof(anet_bitset_t);
    size += galloc->n_nodes * sizeof(struct node_alloc);
    size += galloc->n_leafs * sizeof(struct leaf_alloc);
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (!anet_gallocr_is_repeated_buffer(galloc, i)) {
            size += sizeof(struct anet_dyn_tallocr) + galloc->buf_tallocs[i]->n_chunks * sizeof(struct tallocr_chunk);
        }
    }
    return size;
}

size_t anet_gallocr_get_measured_size(anet_gallocr_t galloc, int buffer_id) {
    ANET_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    size_t size = 0;
    for (int c = 0; c < ANET_VBUFFER_MAX_CHUNKS; c++) {
        size += galloc->pool->measured[buffer_id][c];
    }
    return size;
}

bool anet_gallocr_reserve_n(anet_gallocr_t galloc, struct anet_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return anet_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

bool anet_gallocr_reserve(anet_gallocr_t galloc, struct anet_cgraph *graph) {
    return anet_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void anet_gallocr_init_tensor(anet_gallocr_t galloc, struct anet_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || anet_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without anet-backend
                return;
            }
            anet_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(anet_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            anet_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without anet-backend
                return;
            }
        }
    }
}

static bool anet_gallocr_node_needs_realloc(anet_gallocr_t galloc, struct anet_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (!node->data && !node->view_src) {
        // If we previously had data but don't now then reallocate
        if (talloc->buffer_id < 0) {
            return false;
        }
        node_size = anet_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

static bool anet_gallocr_needs_realloc(anet_gallocr_t galloc, struct anet_cgraph * graph) {
    // an allocator that shares the buffers frees a buffer before it grows it, and leaves it freed if the growth fails
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return true;
        }
    }

    if (galloc->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        ANET_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return true;
    }

    if (galloc->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        ANET_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return true;
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct anet_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!anet_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
#ifndef NDEBUG
            ANET_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return true;
        }

        for (int j = 0; j < ANET_MAX_SRC; j++) {
            struct anet_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!anet_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
#ifndef NDEBUG
                ANET_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

bool anet_gallocr_alloc_graph(anet_gallocr_t galloc, struct anet_cgraph * graph) {
    if (anet_gallocr_needs_realloc(galloc, graph)) {
        if (galloc->n_buffers == 1) {
#ifndef NDEBUG
            ANET_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!anet_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            ANET_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            anet_vbuffer_reset(galloc->buffers[i]);
            if (anet_gallocr_buf_pool_shared(galloc) && anet_vbuffer_has_reset(galloc->buffers[i])) {
                // the reset also freed the state of the tensors of the other allocators
                galloc->pool->gen++;
            }
        }
    }
    galloc->alloc_gen = galloc->pool->gen;

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct anet_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];
        anet_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct anet_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < ANET_MAX_SRC; j++) {
            struct anet_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            anet_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        anet_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

size_t anet_gallocr_get_buffer_size(anet_gallocr_t galloc, int buffer_id) {
    ANET_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return anet_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static struct anet_tensor ** anet_backend_alloc_ctx_tensors_from_buft_collect(
        struct anet_context * ctx, int * n_tensors) {
    int n = 0;
    for (struct anet_tensor * t = anet_get_first_tensor(ctx); t != NULL; t = anet_get_next_tensor(ctx, t)) {
        n++;
    }
    *n_tensors = n;
    if (n == 0) {
        return NULL;
    }

    struct anet_tensor ** tensors = (struct anet_tensor **) malloc(n * sizeof(struct anet_tensor *));
    if (tensors == NULL) {
        ANET_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n * sizeof(struct anet_tensor *));
        return NULL;
    }
    int i = 0;
    for (struct anet_tensor * t = anet_get_first_tensor(ctx); t != NULL; t = anet_get_next_tensor(ctx, t)) {
        tensors[i++] = t;
    }
    return tensors;
}

anet_backend_buffer_t anet_backend_alloc_ctx_tensors_from_buft(struct anet_context * ctx, anet_backend_buffer_type_t buft) {
    ANET_ASSERT(anet_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct anet_tensor ** tensors = anet_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return NULL;
    }

    anet_backend_buffer_t buffer = anet_backend_buft_alloc_buffer_n(buft, tensors, n_tensors);
    free(tensors);
    return buffer;
}

size_t anet_backend_alloc_ctx_tensors_from_buft_size(struct anet_context * ctx, anet_backend_buffer_type_t buft) {
    ANET_ASSERT(anet_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct anet_tensor ** tensors = anet_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return 0;
    }

    size_t nbytes_total = anet_backend_buft_get_alloc_size_n(buft, tensors, n_tensors);
    free(tensors);
    return nbytes_total;
}

anet_backend_buffer_t anet_backend_alloc_ctx_tensors(struct anet_context * ctx, anet_backend_t backend) {
    return anet_backend_alloc_ctx_tensors_from_buft(ctx, anet_backend_get_default_buffer_type(backend));
}
