#pragma once

#ifndef __cplusplus
#error "This header is for C++ only"
#endif

#include "anet.h"
#include "anet-alloc.h"
#include "anet-backend.h"
#include "gguf.h"
#include <memory>

// Smart pointers for anet types

// anet

struct anet_context_deleter { void operator()(anet_context * ctx) { anet_free(ctx); } };
struct gguf_context_deleter { void operator()(gguf_context * ctx) { gguf_free(ctx); } };

typedef std::unique_ptr<anet_context, anet_context_deleter> anet_context_ptr;
typedef std::unique_ptr<gguf_context, gguf_context_deleter> gguf_context_ptr;

// anet-alloc

struct anet_gallocr_deleter { void operator()(anet_gallocr_t galloc) { anet_gallocr_free(galloc); } };

typedef std::unique_ptr<anet_gallocr, anet_gallocr_deleter> anet_gallocr_ptr;

// anet-backend

struct anet_backend_deleter        { void operator()(anet_backend_t backend)       { anet_backend_free(backend); } };
struct anet_backend_buffer_deleter { void operator()(anet_backend_buffer_t buffer) { anet_backend_buffer_free(buffer); } };
struct anet_backend_event_deleter  { void operator()(anet_backend_event_t event)   { anet_backend_event_free(event); } };
struct anet_backend_sched_deleter  { void operator()(anet_backend_sched_t sched)   { anet_backend_sched_free(sched); } };

typedef std::unique_ptr<anet_backend,        anet_backend_deleter>        anet_backend_ptr;
typedef std::unique_ptr<anet_backend_buffer, anet_backend_buffer_deleter> anet_backend_buffer_ptr;
typedef std::unique_ptr<anet_backend_event,  anet_backend_event_deleter>  anet_backend_event_ptr;
typedef std::unique_ptr<anet_backend_sched,  anet_backend_sched_deleter>  anet_backend_sched_ptr;
