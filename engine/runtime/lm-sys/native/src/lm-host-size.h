#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

// What containers take of the heap, for the account of what a model and a context hold beside
// their buffers. An allocator rounds each block up and keeps a word beside it.

inline size_t lm_heap_block_size(size_t size) {
    const size_t granularity = 2*sizeof(void *);
    const size_t with_header = size + sizeof(void *);
    return size == 0 ? 0 : (with_header + granularity - 1)/granularity*granularity;
}

// a node of a std::set or a std::map: three links and the color beside the value
template <typename T>
size_t lm_heap_tree_node_size() {
    return lm_heap_block_size(4*sizeof(void *) + sizeof(T));
}

inline size_t lm_heap_size(const std::string & str) {
    static const size_t inline_capacity = std::string().capacity();
    return str.capacity() > inline_capacity ? lm_heap_block_size(str.capacity() + 1) : 0;
}

template <typename T>
size_t lm_heap_size(const std::vector<T> & vec) {
    return lm_heap_block_size(vec.capacity()*sizeof(T));
}

inline size_t lm_heap_size(const std::vector<std::string> & vec) {
    size_t size = lm_heap_block_size(vec.capacity()*sizeof(std::string));
    for (const auto & str : vec) {
        size += lm_heap_size(str);
    }
    return size;
}

// the buckets and the nodes, each with a link and the hash beside the value, without what the values hold themselves
template <typename K, typename V, typename H>
size_t lm_heap_table_size(const std::unordered_map<K, V, H> & map) {
    return lm_heap_block_size(map.bucket_count()*sizeof(void *)) +
        map.size()*lm_heap_block_size(2*sizeof(void *) + sizeof(typename std::unordered_map<K, V, H>::value_type));
}
