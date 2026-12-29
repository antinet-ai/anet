#import "anet-metal-device.h"
#import "anet-metal-fusion.h"

#import "anet-impl.h"
#import "anet-backend-impl.h"
#import "anet-metal-impl.h"
#import "anet-metal-common.h"

#include <Foundation/Foundation.h>

#include <Metal/Metal.h>

#include <stdatomic.h>

#ifndef TARGET_OS_VISION
#define TARGET_OS_VISION 0
#endif

// create residency sets only on macOS >= 15.0
#if !TARGET_CPU_X86_64 && TARGET_OS_OSX && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000 || \
    TARGET_OS_IOS && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_TV && __TV_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_VISION && __VISION_OS_VERSION_MAX_ALLOWED >= 200000
#define ANET_METAL_HAS_RESIDENCY_SETS 1
#endif

// overload of MTLGPUFamilyMetalX (not available in some environments)
static const NSInteger MTLGPUFamilyMetal3_ANET = 5001;
static const NSInteger MTLGPUFamilyMetal4_ANET = 5002;

// overload of MTLGPUFamilyAppleX (not available in some environments)
static const NSInteger MTLGPUFamilyApple10_ANET = 1010;

// MTLLanguageVersion4_0 is not present in older SDKs
static const NSUInteger MTLLanguageVersion4_0_ANET = 4 << 16;

#if !ANET_METAL_EMBED_LIBRARY
// Here to assist with NSBundle Path Hack
@interface ANETMetalClass : NSObject
@end
@implementation ANETMetalClass
@end
#endif

//
// MTLFunctionConstantValues wrapper
//

struct anet_metal_cv {
    MTLFunctionConstantValues * obj;
};

anet_metal_cv_t anet_metal_cv_init(void) {
    anet_metal_cv_t res = calloc(1, sizeof(struct anet_metal_cv));

    res->obj = [[MTLFunctionConstantValues alloc] init];

    return res;
}

void anet_metal_cv_free(anet_metal_cv_t cv) {
    [cv->obj release];
    free(cv);
}

void anet_metal_cv_set_int16(anet_metal_cv_t cv, int16_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeShort atIndex:idx];
}

void anet_metal_cv_set_int32(anet_metal_cv_t cv, int32_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeInt atIndex:idx];
}

void anet_metal_cv_set_bool(anet_metal_cv_t cv, bool value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeBool atIndex:idx];
}

//
// MTLComputePipelineState wrapper
//

struct anet_metal_pipeline {
    id<MTLComputePipelineState> obj;
};

anet_metal_pipeline_t anet_metal_pipeline_init(void) {
    anet_metal_pipeline_t res = calloc(1, sizeof(struct anet_metal_pipeline));

    *res = (struct anet_metal_pipeline) {
        /*.obj  =*/ nil,
    };

    return res;
}

void anet_metal_pipeline_free(anet_metal_pipeline_t pipeline) {
    [pipeline->obj release];

    free(pipeline);
}

int anet_metal_pipeline_max_theads_per_threadgroup(struct anet_metal_pipeline_with_params pipeline) {
    return pipeline.pipeline->obj.maxTotalThreadsPerThreadgroup;
}

//
// MTLLibrary collection (one library per op-source, compiled separately)
//

// Single source of truth for the per-kind metal libraries. The order here
// defines the enum values and every per-kind table below, so adding a library
// is a one-line change here (plus adding its source to CMakeLists.txt).
//   X(suffix, name): name is both the kernels/<name>.metal basename and the
//   anet_metallib_<name>_{start,end} embed-symbol stem.
#define ANET_METAL_LIBS \
    X(FA_AUX,          fa_aux)         \
    X(FA_F8_E4M3,      fa_f8_e4m3)     \
    X(FA_F16,          fa_f16)         \
    X(FA_F32,          fa_f32)         \
    X(FA_Q4_0,         fa_q4_0)        \
    X(FA_Q4_1,         fa_q4_1)        \
    X(FA_Q5_0,         fa_q5_0)        \
    X(FA_Q5_1,         fa_q5_1)        \
    X(FA_Q8_0,         fa_q8_0)        \
    X(FA_TENSOR,       fa_tensor)      \
    X(FA_VEC_F8_E4M3,  fa_vec_f8_e4m3) \
    X(FA_VEC_F16,      fa_vec_f16)     \
    X(FA_VEC_F32,      fa_vec_f32)     \
    X(FA_VEC_Q4_0,     fa_vec_q4_0)    \
    X(FA_VEC_Q4_1,     fa_vec_q4_1)    \
    X(FA_VEC_Q5_0,     fa_vec_q5_0)    \
    X(FA_VEC_Q5_1,     fa_vec_q5_1)    \
    X(FA_VEC_Q8_0,     fa_vec_q8_0)    \
    X(MUL_MV,          mul_mv)         \
    X(MUL_MV_MMA,      mul_mv_mma)     \
    X(MUL_MM,          mul_mm)         \
    X(MUL_MM_TENSOR,   mul_mm_tensor)  \
    X(QUANTIZE,        quantize)       \
    X(SOFTMAX,         softmax)        \
    X(NORM,            norm)           \
    X(UNARY,           unary)          \
    X(BINBCAST,        binbcast)       \
    X(REDUCE,          reduce)         \
    X(TRI,             tri)            \
    X(SSM,             ssm)            \
    X(WKV,             wkv)            \
    X(GATED_DELTA_NET, gated_delta_net)\
    X(SOLVE_TRI,       solve_tri)      \
    X(ROPE,            rope)           \
    X(CONV,            conv)           \
    X(UPSCALE,         upscale)        \
    X(ARGSORT,         argsort)        \
    X(POOL,            pool)           \
    X(MISC,            misc)

enum anet_metal_lib_kind {
#define X(e, s) ANET_METAL_LIB_##e,
    ANET_METAL_LIBS
#undef X
    ANET_METAL_LIB_COUNT,
};

static const char * const k_lib_names[ANET_METAL_LIB_COUNT] = {
#define X(e, s) [ANET_METAL_LIB_##e] = #s,
    ANET_METAL_LIBS
#undef X
};

struct anet_metal_library {
    // Per-kind compiled libraries. When single_library is true, the whole library
    // (e.g. a pre-compiled default.metallib or a from-source build) lives at
    // objs[0] and the remaining slots are nil.
    id<MTLLibrary> objs[ANET_METAL_LIB_COUNT];
    bool single_library; // true: combined library at objs[0]; false: per-kind libs in objs[*]

    // Routing table: kernel function name -> objs[] index, populated from each
    // compiled library's -[MTLLibrary functionNames]. The actual compiled
    // libraries are the single source of truth for which library owns a kernel,
    // so adding kernels later requires no manual routing maintenance.
    // nil in single_library mode (everything resolves to objs[0]).
    NSMutableDictionary<NSString *, NSNumber *> * fn_to_lib;

    // kernels from a second metallib, resolved ahead of the combined library
    NSSet<NSString *> * override_fns;

    anet_metal_device_t dev;
    anet_metal_pipelines_t pipelines; // cache of compiled pipelines

    NSLock * lock;
};

// Build the fn_to_lib routing table by querying each compiled library's public
// function names. Call once after all per-kind libraries have been compiled.
static void anet_metal_library_build_index(anet_metal_library_t lib) {
    @autoreleasepool {
        NSMutableDictionary<NSString *, NSNumber *> * index = [[NSMutableDictionary alloc] init];
        for (int kind = 0; kind < ANET_METAL_LIB_COUNT; ++kind) {
            for (NSString * fname in [lib->objs[kind] functionNames]) {
                index[fname] = @(kind);
            }
        }
        lib->fn_to_lib = index;
    }
}

// note: defined below, after struct anet_metal_device
static void anet_metal_device_disable_tensor(anet_metal_device_t dev);

// the tensor API headers are exposed to the shader compiler only at Metal language version 4.0
static void anet_metal_compile_options_set_lang(MTLCompileOptions * options, bool has_tensor) {
    if (!has_tensor) {
        return;
    }

    options.languageVersion = (MTLLanguageVersion) MTLLanguageVersion4_0_ANET;
}

// Parse a `#include "name"` line. Returns the quoted name in *include_name on
// success. Whitespace-tolerant; ignores `#include <...>` (system headers).
static bool anet_metal_library_parse_quoted_include(NSString * line, NSString ** include_name) {
    NSScanner * scanner = [NSScanner scannerWithString:line];
    scanner.charactersToBeSkipped = [NSCharacterSet whitespaceCharacterSet];

    if (![scanner scanString:@"#" intoString:NULL] ||
        ![scanner scanString:@"include" intoString:NULL] ||
        ![scanner scanString:@"\"" intoString:NULL]) {
        return false;
    }

    NSString * name = nil;
    if (![scanner scanUpToString:@"\"" intoString:&name]) {
        return false;
    }

    if (include_name) {
        *include_name = name;
    }
    return true;
}

// Recursively inline `#include "name"` directives. System includes (<...>),
// `#if/#else/#endif`, and other preprocessor lines are passed through to the
// Metal compiler unchanged. `#pragma once` is dropped since `seen` already
// guards against double-inclusion.
static bool anet_metal_library_flatten_file(NSMutableString * dst, NSString * path,
                                            NSArray<NSString *> * search_paths,
                                            NSMutableSet<NSString *> * seen, NSError ** error) {
    NSString * key = [path stringByStandardizingPath];
    if ([seen containsObject:key]) {
        return true;
    }
    [seen addObject:key];

    NSString * src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:error];
    if (!src) {
        return false;
    }

    NSFileManager * fm = [NSFileManager defaultManager];
    for (NSString * line in [src componentsSeparatedByString:@"\n"]) {
        NSString * trimmed = [line stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        if ([trimmed isEqualToString:@"#pragma once"]) {
            continue;
        }

        NSString * include_name = nil;
        if (anet_metal_library_parse_quoted_include(line, &include_name)) {
            NSString * resolved = nil;
            for (NSString * dir in search_paths) {
                NSString * candidate = [dir stringByAppendingPathComponent:include_name];
                if ([fm isReadableFileAtPath:candidate]) {
                    resolved = candidate;
                    break;
                }
            }
            if (!resolved) {
                if (error) {
                    NSString * msg = [NSString stringWithFormat:@"could not resolve include \"%@\" from '%@'", include_name, path];
                    *error = [NSError errorWithDomain:@"anet-metal-source-flatten" code:1
                                             userInfo:@{NSLocalizedDescriptionKey: msg}];
                }
                return false;
            }
            if (!anet_metal_library_flatten_file(dst, resolved, search_paths, seen, error)) {
                return false;
            }
            continue;
        }

        [dst appendString:line];
        [dst appendString:@"\n"];
    }

    return true;
}

static NSString * anet_metal_library_flatten_source(NSString * path_source, NSError ** error) {
    // Search paths cover both runtime layout (build/bin/kernels + build/bin)
    // and source-tree layout (anet/src/anet-metal/kernels + anet/src/anet-metal + anet/src).
    NSString * path_kernels = [path_source stringByDeletingLastPathComponent];
    NSString * path_base    = [path_kernels stringByDeletingLastPathComponent];
    NSArray<NSString *> * search_paths = @[
        path_kernels,
        path_base,
        [path_base stringByDeletingLastPathComponent],
    ];

    NSMutableString * src = [[NSMutableString alloc] init];
    NSMutableSet<NSString *> * seen = [NSMutableSet set];

    if (!anet_metal_library_flatten_file(src, path_source, search_paths, seen, error)) {
        [src release];
        return nil;
    }
    return src;
}

// Compile all per-kind libraries in parallel. `source_for_kind` returns the MSL
// source for a kind (the helper takes ownership and releases it), or nil with
// *err set on failure. On success the objs[] slots are populated and the routing
// index is built; on any failure every error is logged and false is returned
// (the caller is responsible for freeing `res`).
static bool anet_metal_library_compile_all(
        anet_metal_library_t res,
        id<MTLDevice> device,
        NSDictionary * prep,
        NSString * (^source_for_kind)(int kind, NSError ** err),
        const char * origin) {
    const int64_t t_start = anet_time_us();

    int64_t  * t_per_lib   = calloc(ANET_METAL_LIB_COUNT, sizeof(int64_t));
    NSError ** err_per_lib = calloc(ANET_METAL_LIB_COUNT, sizeof(NSError *));
    __block atomic_bool any_failure = false;

    dispatch_group_t group = dispatch_group_create();
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (int kind = 0; kind < ANET_METAL_LIB_COUNT; ++kind) {
        dispatch_group_async(group, queue, ^{

            const int64_t t0 = anet_time_us();

            NSError * error = nil;

            NSString * src = source_for_kind(kind, &error);
            if (!src) {
                err_per_lib[kind] = [error retain];
                atomic_store(&any_failure, true);
                return;
            }

            id<MTLLibrary> lib = nil;

            @autoreleasepool {
                MTLCompileOptions * options = [MTLCompileOptions new];
                options.preprocessorMacros = prep;
                anet_metal_compile_options_set_lang(options, anet_metal_device_get_props(res->dev)->has_tensor);

                lib = [device newLibraryWithSource:src options:options error:&error];

                [options release];

                // retain the error before the autorelease pool drains it
                if (!lib) {
                    err_per_lib[kind] = [error retain];
                }
            }

            [src release];

            t_per_lib[kind] = anet_time_us() - t0;

            if (!lib) {
                atomic_store(&any_failure, true);
                return;
            }

            res->objs[kind] = lib;
        });
    }
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    dispatch_release(group);

    const bool ok = !atomic_load(&any_failure);

    if (ok) {
        const int64_t t_total = anet_time_us() - t_start;
        int64_t t_max = 0;
        for (int kind = 0; kind < ANET_METAL_LIB_COUNT; ++kind) {
            ANET_LOG_DEBUG("%s: compiled '%s' library in %.3f sec\n",
                           __func__, k_lib_names[kind], t_per_lib[kind] / 1e6);
            if (t_per_lib[kind] > t_max) t_max = t_per_lib[kind];
        }
        ANET_LOG_INFO("%s: loaded %d libraries from %s in %.3f sec (max single = %.3f sec)\n",
                      __func__, ANET_METAL_LIB_COUNT, origin, t_total / 1e6, t_max / 1e6);

        anet_metal_library_build_index(res);
    } else {
        for (int kind = 0; kind < ANET_METAL_LIB_COUNT; ++kind) {
            if (err_per_lib[kind]) {
                ANET_LOG_ERROR("%s: failed to build '%s' library: %s\n", __func__,
                               k_lib_names[kind], [[err_per_lib[kind] description] UTF8String]);
                [err_per_lib[kind] release];
            }
        }
    }

    free(err_per_lib);
    free(t_per_lib);

    return ok;
}

// look for <name>.metallib as a bundle resource, then next to the running binary
static NSString * anet_metal_find_metallib(NSBundle * bundle, NSString * name) {
    NSError * error = nil;

    NSString * path_lib = [bundle pathForResource:name ofType:@"metallib"];
    if (path_lib == nil) {
        // Try to find the resource in the directory where the current binary located.
        NSString * bin_cur = [[NSProcessInfo processInfo] arguments][0];
        NSString * bin_dir = [bin_cur stringByDeletingLastPathComponent];

        NSString * path_lib_default = [NSString pathWithComponents:@[bin_dir, [name stringByAppendingPathExtension:@"metallib"]]];
        if ([[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
            ANET_LOG_INFO("%s: found '%s'\n", __func__, [path_lib_default UTF8String]);

            NSDictionary * atts = [[NSFileManager defaultManager] attributesOfItemAtPath:path_lib_default error:&error];
            if (atts && atts[NSFileType] == NSFileTypeSymbolicLink) {
                // Optionally, if this is a symlink, try to resolve it.
                path_lib_default = [[NSFileManager defaultManager] destinationOfSymbolicLinkAtPath:path_lib_default error:&error];
                if (path_lib_default && [path_lib_default length] > 0 && ![[path_lib_default substringToIndex:1] isEqualToString:@"/"]) {
                    // It is a relative path, adding the binary directory as directory prefix.
                    path_lib_default = [NSString pathWithComponents:@[bin_dir, path_lib_default]];
                }
                if (!path_lib_default || ![[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
                    // Link to the resource could not be resolved.
                    path_lib_default = nil;
                } else {
                    ANET_LOG_INFO("%s: symlink resolved '%s'\n", __func__, [path_lib_default UTF8String]);
                }
            }
        } else {
            // The resource couldn't be found in the binary's directory.
            path_lib_default = nil;
        }

        path_lib = path_lib_default;
    }

    return path_lib;
}

anet_metal_library_t anet_metal_library_init(anet_metal_device_t dev) {
    id<MTLDevice> device = anet_metal_device_get_obj(dev);

    anet_metal_library_t res = calloc(1, sizeof(struct anet_metal_library));
    res->dev       = dev;
    res->pipelines = anet_metal_pipelines_init();
    res->lock      = [NSLock new];

    // shared MTLCompileOptions preprocessor macros (matches the build-time defines)
    NSMutableDictionary * prep = [NSMutableDictionary dictionary];
    if (anet_metal_device_get_props(dev)->has_bfloat) {
        [prep setObject:@"1" forKey:@"ANET_METAL_HAS_BF16"];
    }
    if (anet_metal_device_get_props(dev)->has_tensor) {
        [prep setObject:@"1" forKey:@"ANET_METAL_HAS_TENSOR"];
    }
#if ANET_METAL_EMBED_LIBRARY
    [prep setObject:@"1" forKey:@"ANET_METAL_EMBED_LIBRARY"];
#endif

#if ANET_METAL_EMBED_LIBRARY
    ANET_LOG_INFO("%s: using embedded metal library\n", __func__);

    // start/end symbols emitted by CMake (see CMakeLists.txt), one pair per kind
#define X(e, s) extern const char anet_metallib_##s##_start[]; extern const char anet_metallib_##s##_end[];
    ANET_METAL_LIBS
#undef X

    static const char * const lib_start[ANET_METAL_LIB_COUNT] = {
#define X(e, s) [ANET_METAL_LIB_##e] = anet_metallib_##s##_start,
    ANET_METAL_LIBS
#undef X
    };
    static const char * const lib_end[ANET_METAL_LIB_COUNT] = {
#define X(e, s) [ANET_METAL_LIB_##e] = anet_metallib_##s##_end,
    ANET_METAL_LIBS
#undef X
    };

    const bool ok = anet_metal_library_compile_all(res, device, prep,
        ^NSString * (int kind, NSError ** err) {
            (void) err;
            return [[NSString alloc] initWithBytes:lib_start[kind]
                                            length:(lib_end[kind] - lib_start[kind])
                                          encoding:NSUTF8StringEncoding];
        }, "embedded data");

    if (!ok) {
        anet_metal_library_free(res);
        return NULL;
    }

    return res;
#else
#ifdef SWIFT_PACKAGE
    NSBundle * bundle = SWIFTPM_MODULE_BUNDLE;
#else
    NSBundle * bundle = [NSBundle bundleForClass:[ANETMetalClass class]];
#endif

    const int64_t t_start = anet_time_us();

    NSError * error = nil;
    NSString * path_lib = anet_metal_find_metallib(bundle, @"default");

    if (path_lib != nil) {
        // pre-compiled library found: a single combined default.metallib
        NSURL * libURL = [NSURL fileURLWithPath:path_lib];
        ANET_LOG_INFO("%s: loading '%s'\n", __func__, [path_lib UTF8String]);

        res->objs[0]        = [device newLibraryWithURL:libURL error:&error];
        res->single_library = true;
        if (!res->objs[0]) {
            ANET_LOG_ERROR("%s: error: %s\n", __func__, [[error description] UTF8String]);
            anet_metal_library_free(res);
            return NULL;
        }

        // the tensor API kernels are built into a separate metallib
        if (anet_metal_device_get_props(dev)->has_tensor) {
            NSString * path_mm = anet_metal_find_metallib(bundle, @"anet-tensor");

            id<MTLLibrary> lib_mm = nil;
            if (path_mm != nil) {
                lib_mm = [device newLibraryWithURL:[NSURL fileURLWithPath:path_mm] error:&error];
                if (!lib_mm && error) {
                    ANET_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
                }
            }

            if (lib_mm) {
                ANET_LOG_INFO("%s: loaded '%s'\n", __func__, [path_mm UTF8String]);

                res->objs[ANET_METAL_LIB_MUL_MM] = [lib_mm retain];
                res->override_fns                = [[NSSet setWithArray:[lib_mm functionNames]] retain];
            } else {
                ANET_LOG_INFO("%s: anet-tensor.metallib not found - disabling the tensor API\n", __func__);

                anet_metal_device_disable_tensor(dev);
            }
        }

        ANET_LOG_INFO("%s: loaded in %.3f sec\n", __func__, (anet_time_us() - t_start) / 1e6);
        return res;
    }

    // no pre-compiled metallib: fall back to compiling each kernel source separately
    ANET_LOG_INFO("%s: default.metallib not found, loading kernel sources\n", __func__);

    NSString * path_resource = [[NSProcessInfo processInfo].environment objectForKey:@"ANET_METAL_PATH_RESOURCES"];
    if (path_resource) {
        ANET_LOG_INFO("%s: ANET_METAL_PATH_RESOURCES = %s\n", __func__, [path_resource UTF8String]);
    }

    // resolve each kind's source path up front (file lookup/logging stays on the calling thread)
    NSString ** path_per_kind = calloc(ANET_METAL_LIB_COUNT, sizeof(NSString *));
    for (int kind = 0; kind < ANET_METAL_LIB_COUNT; ++kind) {
        NSString * rel = [NSString stringWithFormat:@"kernels/%s.metal", k_lib_names[kind]];

        NSString * path_source = nil;
        if (path_resource) {
            path_source = [path_resource stringByAppendingPathComponent:rel];
        } else {
            NSString * stem = [NSString stringWithFormat:@"kernels/%s", k_lib_names[kind]];
            path_source = [bundle pathForResource:stem ofType:@"metal"];
        }

        if (path_source == nil || ![[NSFileManager defaultManager] isReadableFileAtPath:path_source]) {
            ANET_LOG_WARN("%s: could not locate %s in bundle, falling back to cwd\n", __func__, [rel UTF8String]);
            path_source = rel;
        }

        ANET_LOG_DEBUG("%s: loading '%s'\n", __func__, [path_source UTF8String]);

        path_per_kind[kind] = [path_source retain];
    }

    const bool ok = anet_metal_library_compile_all(res, device, prep,
        ^NSString * (int kind, NSError ** err) {
            return anet_metal_library_flatten_source(path_per_kind[kind], err);
        }, "source");

    for (int kind = 0; kind < ANET_METAL_LIB_COUNT; ++kind) {
        [path_per_kind[kind] release];
    }
    free(path_per_kind);

    if (!ok) {
        anet_metal_library_free(res);
        return NULL;
    }

    return res;
#endif
}

anet_metal_library_t anet_metal_library_init_from_source(anet_metal_device_t dev, const char * source, bool verbose) {
    if (source == NULL) {
        ANET_LOG_ERROR("%s: source is NULL\n", __func__);
        return NULL;
    }

    id<MTLDevice> device = anet_metal_device_get_obj(dev);
    id<MTLLibrary> library = nil;
    NSError * error = nil;

    const int64_t t_start = anet_time_us();

    NSString * src = [[NSString alloc] initWithBytes:source
                                              length:strlen(source)
                                            encoding:NSUTF8StringEncoding];
    if (!src) {
        ANET_LOG_ERROR("%s: failed to create NSString from source\n", __func__);
        return NULL;
    }

    @autoreleasepool {
        NSMutableDictionary * prep = [NSMutableDictionary dictionary];

        MTLCompileOptions * options = [MTLCompileOptions new];
        options.preprocessorMacros = prep;
        anet_metal_compile_options_set_lang(options, anet_metal_device_get_props(dev)->has_tensor);

        library = [device newLibraryWithSource:src options:options error:&error];
        if (error) {
            if (verbose) {
                ANET_LOG_ERROR("%s: error compiling source: %s\n", __func__, [[error description] UTF8String]);
            } else {
                ANET_LOG_ERROR("%s: error compiling source\n", __func__);
            }
            library = nil;
        }

        [options release];
    }

    [src release];

    if (!library) {
        if (verbose) {
            ANET_LOG_ERROR("%s: failed to create Metal library from source\n", __func__);
        }

        return NULL;
    }

    if (verbose) {
        ANET_LOG_INFO("%s: compiled in %.3f sec\n", __func__, (anet_time_us() - t_start) / 1e6);
    }

    anet_metal_library_t res = calloc(1, sizeof(struct anet_metal_library));
    if (!res) {
        ANET_LOG_ERROR("%s: calloc failed\n", __func__);
        return NULL;
    }

    res->objs[0]        = library;
    res->single_library = true;
    res->dev            = dev;
    res->pipelines      = anet_metal_pipelines_init();
    res->lock           = [NSLock new];

    return res;
}

void anet_metal_library_free(anet_metal_library_t lib) {
    if (!lib) {
        return;
    }

    for (int kind = 0; kind < ANET_METAL_LIB_COUNT; ++kind) {
        if (lib->objs[kind]) {
            [lib->objs[kind] release];
        }
    }

    if (lib->fn_to_lib) {
        [lib->fn_to_lib release];
    }

    if (lib->override_fns) {
        [lib->override_fns release];
    }

    anet_metal_pipelines_free(lib->pipelines);

    [lib->lock release];

    free(lib);
}

anet_metal_device_t anet_metal_library_get_device(anet_metal_library_t lib) {
    return lib->dev;
}

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline(anet_metal_library_t lib, const char * name) {
    [lib->lock lock];

    struct anet_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    res.pipeline = anet_metal_pipelines_get(lib->pipelines, name);

    [lib->lock unlock];

    return res;
}

struct anet_metal_pipeline_with_params anet_metal_library_compile_pipeline(anet_metal_library_t lib, const char * base, const char * name, anet_metal_cv_t cv) {
    struct anet_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    [lib->lock lock];

    res.pipeline = anet_metal_pipelines_get(lib->pipelines, name);
    if (res.pipeline) {
        [lib->lock unlock];

        return res;
    }

    @autoreleasepool {
        NSError * error = nil;

        NSString * base_func = [NSString stringWithUTF8String:base];

        ANET_LOG_DEBUG("%s: compiling pipeline: base = '%s', name = '%s'\n", __func__, base, name);

        // route to the library that actually defines this kernel; fn_to_lib is
        // built from -[MTLLibrary functionNames] so it's always in sync
        int lib_idx = 0;
        if (lib->override_fns && [lib->override_fns containsObject:base_func]) {
            lib_idx = ANET_METAL_LIB_MUL_MM;
        } else if (!lib->single_library) {
            NSNumber * idx = lib->fn_to_lib[base_func];
            if (!idx) {
                [lib->lock unlock];

                ANET_LOG_ERROR("%s: kernel not found in any metal library: base = '%s', name = '%s'\n", __func__, base, name);

                return res;
            }
            lib_idx = [idx intValue];
        }

        id<MTLLibrary> mtl_lib = lib->objs[lib_idx];

        id<MTLFunction> mtl_function;
        if (!cv) {
            mtl_function = [mtl_lib newFunctionWithName:base_func];
        } else {
            mtl_function = [mtl_lib newFunctionWithName:base_func constantValues:cv->obj error:&error];
        }
        if (!mtl_function) {
            [lib->lock unlock];

            ANET_LOG_ERROR("%s: failed to compile pipeline: base = '%s', name = '%s'\n", __func__, base, name);
            if (error) {
                ANET_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
            }

            return res;
        }

        id<MTLDevice> device = anet_metal_device_get_obj(lib->dev);
        id<MTLComputePipelineState> obj = [device newComputePipelineStateWithFunction:mtl_function error:&error];

        [mtl_function release];

        if (!obj) {
            [lib->lock unlock];

            ANET_LOG_ERROR("%s: failed to create pipeline state: base = '%s', name = '%s'\n", __func__, base, name);
            if (error) {
                ANET_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
            }

            return res;
        }

        ANET_LOG_DEBUG("%s: loaded %-40s %16p | th_max = %4d | th_width = %4d\n", __func__, name,
                (void *) obj,
                (int)    obj.maxTotalThreadsPerThreadgroup,
                (int)    obj.threadExecutionWidth);

        if (obj.maxTotalThreadsPerThreadgroup == 0 || obj.threadExecutionWidth == 0) {
            [obj release];

            [lib->lock unlock];

            ANET_LOG_ERROR("%s: incompatible pipeline %s\n", __func__, name);

            return res;
        }

        res.pipeline = anet_metal_pipeline_init();
        res.pipeline->obj = obj;

        anet_metal_pipelines_add(lib->pipelines, name, res.pipeline);
    }

    [lib->lock unlock];

    return res;
}

//
// MTLComputeCommandEncoder wrapper
//

struct anet_metal_encoder {
    id<MTLComputeCommandEncoder> obj;
};

anet_metal_encoder_t anet_metal_encoder_init(anet_metal_cmd_buf_t cmd_buf_raw, bool concurrent) {
    anet_metal_encoder_t res = calloc(1, sizeof(struct anet_metal_encoder));

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    if (concurrent) {
        res->obj = [cmd_buf computeCommandEncoderWithDispatchType: MTLDispatchTypeConcurrent];
    } else {
        res->obj = [cmd_buf computeCommandEncoder];
    }

    [res->obj retain];

    return res;
}

void anet_metal_encoder_free(anet_metal_encoder_t encoder) {
    [encoder->obj release];
    free(encoder);
}

void anet_metal_encoder_debug_group_push(anet_metal_encoder_t encoder, const char * name) {
    @autoreleasepool {
        [encoder->obj pushDebugGroup:[NSString stringWithCString:name encoding:NSUTF8StringEncoding]];
    }
}

void anet_metal_encoder_debug_group_pop (anet_metal_encoder_t encoder) {
    [encoder->obj popDebugGroup];
}

void anet_metal_encoder_set_pipeline(anet_metal_encoder_t encoder, struct anet_metal_pipeline_with_params pipeline) {
    if (!pipeline.pipeline) {
        ANET_ABORT("%s: nil Metal pipeline (missing kernel; see compile_pipeline log above)\n", __func__);
    }

    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];
}

void anet_metal_encoder_set_bytes(anet_metal_encoder_t encoder, void * data, size_t size, int idx) {
    [encoder->obj setBytes:data length:size atIndex:idx];
}

void anet_metal_encoder_set_buffer(anet_metal_encoder_t encoder, struct anet_metal_buffer_id buffer, int idx) {
    [encoder->obj setBuffer:buffer.metal offset:buffer.offs atIndex:idx];
}

void anet_metal_encoder_set_threadgroup_memory_size(anet_metal_encoder_t encoder, size_t size, int idx) {
    // ref: https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setthreadgroupmemorylength(_:index:)
    ANET_ASSERT(size % 16 == 0);

    [encoder->obj setThreadgroupMemoryLength:size atIndex:idx];
}

void anet_metal_encoder_dispatch_threadgroups(anet_metal_encoder_t encoder, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2) {
    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2) threadsPerThreadgroup:MTLSizeMake(tptg0, tptg1, tptg2)];
}

void anet_metal_encoder_memory_barrier(anet_metal_encoder_t encoder) {
    [encoder->obj memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void anet_metal_encoder_end_encoding(anet_metal_encoder_t encoder) {
    [encoder->obj endEncoding];
}

struct anet_metal_device {
    id<MTLDevice> mtl_device;

    // a single global queue shared by all Metal backends
    // technically not needed for devices with unified memory, but enables discrete GPUs support
    id<MTLCommandQueue> mtl_queue;

    anet_metal_rsets_t rsets;

    anet_metal_library_t library;

    struct anet_metal_device_props props;

    // shared fusion debugging context
    struct anet_metal_fusion_info * finfo;

    // virtual address for GPU memory allocations
    atomic_uintptr_t addr_virt;
};

//
// MTLResidenceSet wrapper
//

struct anet_metal_rsets {
    NSLock * lock;

    NSMutableArray * data;

    // number of seconds since the last graph computation
    // keep the residency sets wired for that amount of time to avoid being collected by the OS
    int keep_alive_s;
    int loops_per_s;
    int time_per_loop_ms;

    // background heartbeat thread to keep the residency sets alive
    atomic_bool d_stop;
    atomic_int  d_loop;

    dispatch_group_t d_group;
};

#if defined(ANET_METAL_HAS_RESIDENCY_SETS)
static void anet_metal_dummy_work(anet_metal_device_t dev) {
    if (dev->mtl_queue == nil) {
        return;
    }

    @autoreleasepool {
        // perform a minimal dummy operation on the GPU
        id<MTLBuffer> buf = [dev->mtl_device newBufferWithLength:1 options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cmd_buf = [dev->mtl_queue commandBuffer];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:buf range:NSMakeRange(0, 1) value:0];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [buf release];
    }
}
#endif

anet_metal_rsets_t anet_metal_rsets_init(anet_metal_device_t dev) {
    anet_metal_rsets_t res = calloc(1, sizeof(struct anet_metal_rsets));

    res->lock = [[NSLock alloc] init];
    res->data = [[NSMutableArray alloc] init];

    // by default keep the memory wired for 3 minutes
    res->keep_alive_s = 3*60;

    const char * ANET_METAL_RESIDENCY_KEEP_ALIVE_S = getenv("ANET_METAL_RESIDENCY_KEEP_ALIVE_S");
    if (ANET_METAL_RESIDENCY_KEEP_ALIVE_S) {
        res->keep_alive_s = atoi(ANET_METAL_RESIDENCY_KEEP_ALIVE_S);
    }

    if (res->keep_alive_s <= 0) {
        res->keep_alive_s = 3*60;
    }

    res->time_per_loop_ms = 5;
    res->loops_per_s = 1000/res->time_per_loop_ms;

    ANET_LOG_INFO("%s: creating a residency set collection (keep_alive = %d s)\n", __func__, res->keep_alive_s);

    atomic_store_explicit(&res->d_stop, false, memory_order_relaxed);
    atomic_store_explicit(&res->d_loop, res->loops_per_s*res->keep_alive_s, memory_order_relaxed);

    res->d_group = dispatch_group_create();

    // start a background thread that periodically requests residency for all the currently active sets in the collection
    // the requests stop after a certain amount of time (keep_alive_s) of inactivity
    dispatch_queue_t d_queue = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    dispatch_group_async(res->d_group, d_queue, ^{
#if defined(ANET_METAL_HAS_RESIDENCY_SETS)
        if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
              while (!atomic_load_explicit(&res->d_stop, memory_order_relaxed)) {
                  if (atomic_load_explicit(&res->d_loop, memory_order_relaxed) > 0) {
                      [res->lock lock];

                      for (int i = 0; i < (int) res->data.count; ++i) {
                          [res->data[i] requestResidency];
                      }

                      atomic_fetch_sub_explicit(&res->d_loop, 1, memory_order_relaxed);

                      [res->lock unlock];
                  }

                  usleep(res->time_per_loop_ms * 1000);
              }
        }
#endif
    });

#if defined(ANET_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        // workaround for residency set memory not being released if no GPU operation occurs
        // https://developer.apple.com/forums/thread/839089
        anet_metal_dummy_work(dev);
    }
#endif

    return res;
}

void anet_metal_rsets_free(anet_metal_rsets_t rsets) {
    if (rsets == NULL) {
        return;
    }

    // note: if you hit this assert, most likely you haven't deallocated all Metal resources before exiting
    ANET_ASSERT([rsets->data count] == 0);

    atomic_store_explicit(&rsets->d_stop, true, memory_order_relaxed);

    dispatch_group_wait(rsets->d_group, DISPATCH_TIME_FOREVER);
    dispatch_release(rsets->d_group);

    [rsets->data release];
    [rsets->lock release];

    free(rsets);
}

static const struct {
    const char *              name;
    const char *              token;
    enum anet_metal_device_id id;
} k_metal_devices[] = {
#define DEV(name, id) { name, #id, id }
    DEV("M1",       ANET_METAL_DEVICE_M1),
    DEV("M1 Pro",   ANET_METAL_DEVICE_M1_PRO),
    DEV("M1 Max",   ANET_METAL_DEVICE_M1_MAX),
    DEV("M1 Ultra", ANET_METAL_DEVICE_M1_ULTRA),
    DEV("M2",       ANET_METAL_DEVICE_M2),
    DEV("M2 Pro",   ANET_METAL_DEVICE_M2_PRO),
    DEV("M2 Max",   ANET_METAL_DEVICE_M2_MAX),
    DEV("M2 Ultra", ANET_METAL_DEVICE_M2_ULTRA),
    DEV("M3",       ANET_METAL_DEVICE_M3),
    DEV("M3 Pro",   ANET_METAL_DEVICE_M3_PRO),
    DEV("M3 Max",   ANET_METAL_DEVICE_M3_MAX),
    DEV("M3 Ultra", ANET_METAL_DEVICE_M3_ULTRA),
    DEV("M4",       ANET_METAL_DEVICE_M4),
    DEV("M4 Pro",   ANET_METAL_DEVICE_M4_PRO),
    DEV("M4 Max",   ANET_METAL_DEVICE_M4_MAX),
    DEV("M5",       ANET_METAL_DEVICE_M5),
    DEV("M5 Pro",   ANET_METAL_DEVICE_M5_PRO),
    DEV("M5 Max",   ANET_METAL_DEVICE_M5_MAX),
    DEV("M5 Ultra", ANET_METAL_DEVICE_M5_ULTRA),
    DEV("A18 Pro",  ANET_METAL_DEVICE_A18_PRO),
#undef DEV
};

static enum anet_metal_device_id anet_metal_device_id_parse(const char * name) {
    if (!name) {
        return ANET_METAL_DEVICE_GENERIC;
    }

    static const char prefix[] = "Apple ";
    if (strncmp(name, prefix, sizeof(prefix) - 1) != 0) {
        return ANET_METAL_DEVICE_GENERIC;
    }
    const char * suffix = name + sizeof(prefix) - 1;

    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (strcmp(suffix, k_metal_devices[i].name) == 0) {
            return k_metal_devices[i].id;
        }
    }
    return ANET_METAL_DEVICE_GENERIC;
}

const char * anet_metal_device_id_token(enum anet_metal_device_id id) {
    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (k_metal_devices[i].id == id) {
            return k_metal_devices[i].token;
        }
    }
    return "ANET_METAL_DEVICE_GENERIC";
}

static bool anet_metal_has_tensor(id<MTLDevice> device) {
    if (![device supportsFamily:MTLGPUFamilyMetal4_ANET]) {
        return false;
    }

    if (getenv("ANET_METAL_TENSOR_DISABLE") != NULL) {
        return false;
    }

    if (getenv("ANET_METAL_TENSOR_ENABLE") != NULL) {
        return true;
    }

    // enable the tensor API by default for M5+ and A19+
    // disable it for older chips because with the current implementation it is not useful
    // - M2 Ultra:   ~5% slower
    // - M4, M4 Max: no significant difference
    //
    // TODO: try to update the tensor API kernels to at least match the simdgroup performance
    if ([device supportsFamily:MTLGPUFamilyApple10_ANET]) {
        return true;
    }

    ANET_LOG_INFO("%s: tensor API disabled for pre-M5 and pre-A19 devices\n", __func__);
    return false;
}

anet_metal_device_t anet_metal_device_init(int device, int n_devices) {
    anet_metal_device_t dev = calloc(1, sizeof(struct anet_metal_device));

    assert(dev != NULL);

    @autoreleasepool {
        if (dev->mtl_device == nil) {
            dev->mtl_device = MTLCreateSystemDefaultDevice();

            if (dev->mtl_device) {
                dev->mtl_queue = [dev->mtl_device newCommandQueue];
                if (dev->mtl_queue == nil) {
                    ANET_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
                }

                dev->addr_virt = 0x000000400ULL;

                dev->props.device = device;

                // the Metal backend uses the system default device as the single physical device;
                // additional (virtual) devices are emulated on top of it via ANET_METAL_DEVICES
                dev->props.device_phys = 0;
                dev->props.device_virt = device;

                dev->props.has_simdgroup_reduction  = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_simdgroup_reduction |= [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3_ANET];

                dev->props.has_simdgroup_mm = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_unified_memory = dev->mtl_device.hasUnifiedMemory;

                dev->props.has_bfloat  = [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3_ANET];
                dev->props.has_bfloat |= [dev->mtl_device supportsFamily:MTLGPUFamilyApple6];
                if (getenv("ANET_METAL_BF16_DISABLE") != NULL) {
                    dev->props.has_bfloat = false;
                }

                dev->props.has_tensor = anet_metal_has_tensor(dev->mtl_device);

                // double-check that the tensor API compiles
                if (dev->props.has_tensor) {
                    const char * src_tensor_f16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device  half, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device  half, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    ANET_LOG_INFO("%s: testing tensor API for f16 support\n", __func__);
                    anet_metal_library_t lib = anet_metal_library_init_from_source(dev, src_tensor_f16, false);
                    if (lib == NULL) {
                        ANET_LOG_WARN("%s: - the tensor API is not supported in this environment - disabling\n", __func__);
                        dev->props.has_tensor = false;
                    } else {
                        struct anet_metal_pipeline_with_params ppl = anet_metal_library_compile_pipeline(lib, "dummy_kernel", "dummy_kernel", nil);
                        if (!ppl.pipeline) {
                            ANET_LOG_WARN("%s: - the tensor API is not supported in this environment - disabling\n", __func__);
                            dev->props.has_tensor = false;
                        }

                        anet_metal_library_free(lib);
                    }
                }

                // try to compile a dummy kernel to determine if the tensor API is supported for bfloat
                if (dev->props.has_tensor && dev->props.has_bfloat) {
                    const char * src_tensor_bf16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    ANET_LOG_INFO("%s: testing tensor API for bfloat support\n", __func__);
                    anet_metal_library_t lib = anet_metal_library_init_from_source(dev, src_tensor_bf16, false);
                    if (lib == NULL) {
                        ANET_LOG_WARN("%s: - the tensor API does not support bfloat - disabling bfloat support\n", __func__);
                        dev->props.has_bfloat = false;
                    } else {
                        struct anet_metal_pipeline_with_params ppl = anet_metal_library_compile_pipeline(lib, "dummy_kernel", "dummy_kernel", nil);
                        if (!ppl.pipeline) {
                            ANET_LOG_WARN("%s: - the tensor API does not support bfloat - disabling bfloat support\n", __func__);
                            dev->props.has_bfloat = false;
                        }

                        anet_metal_library_free(lib);
                    }
                }

                dev->props.use_residency_sets = true;
#if defined(ANET_METAL_HAS_RESIDENCY_SETS)
                dev->props.use_residency_sets = getenv("ANET_METAL_NO_RESIDENCY") == nil;
#endif

                dev->props.use_shared_buffers = dev->props.has_unified_memory;
#if TARGET_OS_OSX && TARGET_CPU_X86_64
                // In case of eGPU, shared memory may be preferable.
                dev->props.use_shared_buffers |= [dev->mtl_device location] == MTLDeviceLocationExternal;
#endif
                if (getenv("ANET_METAL_SHARED_BUFFERS_DISABLE") != NULL) {
                    dev->props.use_shared_buffers = false;
                }
                if (getenv("ANET_METAL_SHARED_BUFFERS_ENABLE") != NULL) {
                    dev->props.use_shared_buffers = true;
                }

                dev->props.device_id = anet_metal_device_id_parse([[dev->mtl_device name] UTF8String]);

                dev->props.op_offload_min_batch_size  = getenv("ANET_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("ANET_OP_OFFLOAD_MIN_BATCH")) : 32;

                dev->props.max_buffer_size            = dev->mtl_device.maxBufferLength;
                dev->props.max_theadgroup_memory_size = dev->mtl_device.maxThreadgroupMemoryLength;
                if (@available(macOS 10.12, iOS 16.0, *)) {
                    dev->props.max_working_set_size   = dev->mtl_device.recommendedMaxWorkingSetSize;
                } else {
                    dev->props.max_working_set_size   = dev->mtl_device.maxBufferLength;
                }

                {
                    const char * val = getenv("ANET_METAL_FUSION_DEBUG");
                    dev->finfo = anet_metal_fusion_info_init(
                            getenv("ANET_METAL_FUSION_DISABLE") == nil,
                            val ? atoi(val) : 0);
                }

                snprintf(dev->props.name, sizeof(dev->props.name), "%s%d", "MTL", device);
                const char * gpu_name = [[dev->mtl_device name] UTF8String];
                if (n_devices > 1) {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s (dev p%d/v%d)",
                             gpu_name, dev->props.device_phys, dev->props.device_virt);
                } else {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s", gpu_name);
                }

                dev->library = anet_metal_library_init(dev);
                if (!dev->library) {
                    ANET_LOG_ERROR("%s: error: failed to create library\n", __func__);
                }

                if (dev->props.use_residency_sets) {
                    dev->rsets = anet_metal_rsets_init(dev);
                } else {
                    dev->rsets = nil;
                }

                // print MTL GPU family:
                ANET_LOG_INFO("%s: GPU name:   %s (%s)\n", __func__, dev->props.name, dev->props.desc);

                // determine max supported GPU family
                // https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
                // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
                {
                    for (int i = MTLGPUFamilyApple1 + 20; i >= MTLGPUFamilyApple1; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            dev->props.gpu_family = i - (int) MTLGPUFamilyApple1 + 1;
                            ANET_LOG_INFO("%s: GPU family: MTLGPUFamilyApple%d  (%d)\n", __func__, dev->props.gpu_family, i);
                            break;
                        }
                    }

#if TARGET_CPU_X86_64
                    for (int i = MTLGPUFamilyCommon1 + 5; i >= MTLGPUFamilyCommon1; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            ANET_LOG_INFO("%s: GPU family: MTLGPUFamilyCommon%d (%d)\n", __func__, i - (int) MTLGPUFamilyCommon1 + 1, i);
                            break;
                        }
                    }
#endif

                    for (int i = MTLGPUFamilyMetal3_ANET + 5; i >= MTLGPUFamilyMetal3_ANET; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            ANET_LOG_INFO("%s: GPU family: MTLGPUFamilyMetal%d  (%d)\n", __func__, i - (int) MTLGPUFamilyMetal3_ANET + 3, i);
                            break;
                        }
                    }
                }

                ANET_LOG_INFO("%s: simdgroup reduction   = %s\n", __func__, dev->props.has_simdgroup_reduction ? "true" : "false");
                ANET_LOG_INFO("%s: simdgroup matrix mul. = %s\n", __func__, dev->props.has_simdgroup_mm        ? "true" : "false");
                ANET_LOG_INFO("%s: has unified memory    = %s\n", __func__, dev->props.has_unified_memory      ? "true" : "false");
                ANET_LOG_INFO("%s: has bfloat            = %s\n", __func__, dev->props.has_bfloat              ? "true" : "false");
                ANET_LOG_INFO("%s: has tensor            = %s\n", __func__, dev->props.has_tensor              ? "true" : "false");
                ANET_LOG_INFO("%s: use residency sets    = %s\n", __func__, dev->props.use_residency_sets      ? "true" : "false");
                ANET_LOG_INFO("%s: use shared buffers    = %s\n", __func__, dev->props.use_shared_buffers      ? "true" : "false");

#if TARGET_OS_OSX || (TARGET_OS_IOS && __clang_major__ >= 15)
                if (@available(macOS 10.12, iOS 16.0, *)) {
                    ANET_LOG_INFO("%s: recommendedMaxWorkingSetSize  = %8.2f MB\n", __func__, dev->props.max_working_set_size / 1e6);
                }
#endif
            }
        }
    }

    return dev;
}

void anet_metal_device_free(anet_metal_device_t dev) {
    assert(dev != NULL);

    @autoreleasepool {
        anet_metal_fusion_info_free(dev->finfo);

        anet_metal_rsets_free(dev->rsets);

        anet_metal_library_free(dev->library);
        dev->library = NULL;

        if (dev->mtl_queue) {
            [dev->mtl_queue release];
            dev->mtl_queue = nil;
        }

        if (dev->mtl_device) {
            [dev->mtl_device release];
            dev->mtl_device = nil;
        }
    }

    free(dev);
}

void * anet_metal_device_get_obj(anet_metal_device_t dev) {
    return dev->mtl_device;
}

void * anet_metal_device_get_queue(anet_metal_device_t dev) {
    return dev->mtl_queue;
}

anet_metal_library_t anet_metal_device_get_library(anet_metal_device_t dev) {
    return dev->library;
}

void anet_metal_device_rsets_add(anet_metal_device_t dev, anet_metal_rset_t rset) {
    if (rset == nil) {
        return;
    }

    ANET_ASSERT(dev->rsets);

    [dev->rsets->lock lock];

    [dev->rsets->data addObject:rset];

    [dev->rsets->lock unlock];
}

void anet_metal_device_rsets_rm(anet_metal_device_t dev, anet_metal_rset_t rset) {
    if (rset == nil) {
        return;
    }

    ANET_ASSERT(dev->rsets);

    [dev->rsets->lock lock];

    [dev->rsets->data removeObject:rset];

    [dev->rsets->lock unlock];
}

void anet_metal_device_rsets_keep_alive(anet_metal_device_t dev) {
    if (dev->rsets == NULL) {
        return;
    }

    atomic_store_explicit(&dev->rsets->d_loop, dev->rsets->loops_per_s*dev->rsets->keep_alive_s, memory_order_relaxed);
}

struct anet_metal_event {
    void * obj; // id<MTLSharedEvent>

    atomic_int value;
};

void anet_metal_event_encode_signal(anet_metal_event_t ev, anet_metal_cmd_buf_t cmd_buf_raw) {
    id<MTLSharedEvent> event = (id<MTLSharedEvent>)ev->obj;

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    [cmd_buf encodeSignalEvent:event value:atomic_fetch_add_explicit(&ev->value, 1, memory_order_relaxed) + 1];
}

void anet_metal_event_encode_wait(anet_metal_event_t ev, anet_metal_cmd_buf_t cmd_buf_raw) {
    id<MTLSharedEvent> event = (id<MTLSharedEvent>)ev->obj;

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    [cmd_buf encodeWaitForEvent:event value:atomic_load_explicit(&ev->value, memory_order_relaxed)];
}

anet_metal_event_t anet_metal_device_event_init(anet_metal_device_t dev) {
    id<MTLSharedEvent> event = [dev->mtl_device newSharedEvent];

    anet_metal_event_t ev = calloc(1, sizeof(struct anet_metal_event));

    ev->obj = (__bridge void *)event;
    ev->value = 0;

    return ev;
}

void anet_metal_device_event_free(anet_metal_device_t dev, anet_metal_event_t ev) {
    @autoreleasepool {
        id<MTLSharedEvent> event = ev->obj;
        [event release];

        free(ev);

        ANET_UNUSED(dev);
    }
}

void anet_metal_device_event_synchronize(anet_metal_device_t dev, anet_metal_event_t ev) {
    id<MTLSharedEvent> event = ev->obj;
    const bool res = [event waitUntilSignaledValue:atomic_load_explicit(&ev->value, memory_order_relaxed) timeoutMS:60000];
    if (!res) {
        ANET_ABORT("%s: failed to wait for event\n", __func__);
    }

    ANET_UNUSED(dev);
}

void anet_metal_device_get_memory(anet_metal_device_t dev, size_t * free, size_t * total) {
    if (@available(macOS 10.12, iOS 16.0, *)) {
        *total     = dev->mtl_device.recommendedMaxWorkingSetSize;
        size_t cur = dev->mtl_device.currentAllocatedSize;
        // it's possible to allocate more than `recommendedMaxWorkingSetSize`
        *free      = *total > cur ? *total - cur : 0;
    } else {
        *free = 0;
        *total = 0;
    }
}

static bool anet_metal_supports_mul_mat_src1_prec(const struct anet_tensor * op, bool has_bfloat) {
    ANET_ASSERT(op->op == ANET_OP_MUL_MAT || op->op == ANET_OP_MUL_MAT_ID);

    const enum anet_prec prec = anet_prec_get_src(op, 1);

    if (prec == ANET_PREC_F32) {
        return true;
    }
    if (prec == ANET_PREC_BF16) {
        return has_bfloat && op->src[1]->type == ANET_TYPE_F32;
    }
    return true;
}

static bool anet_metal_supports_mul_mat_op(
        bool has_simdgroup_reduction,
        const struct anet_tensor * op,
        bool src0_f16_has_mv,
        bool mm_path) {
    if (!has_simdgroup_reduction ||
        op->src[0]->type == ANET_TYPE_PTQ1_0) {
        return false;
    }

    if (op->src[0]->type == ANET_TYPE_F8_E4M3) {
        return true;
    }

    // BF16 src1 kernels: mul_mv for F32 and BF16 src0, mul_mm for BF16 src0
    if (op->src[1]->type == ANET_TYPE_BF16) {
        return op->op == ANET_OP_MUL_MAT && (op->src[0]->type == ANET_TYPE_BF16 || (op->src[0]->type == ANET_TYPE_F32 && !mm_path));
    }

    if (op->src[1]->type != ANET_TYPE_F16) {
        return true;
    }

    if (op->src[0]->type == ANET_TYPE_BF16) {
        return false;
    }

    if (src0_f16_has_mv && op->src[0]->type == ANET_TYPE_F16) {
        return true;
    }

    return mm_path;
}

static bool anet_metal_supports_cpy_type(enum anet_type tsrc, enum anet_type tdst) {
    if (tsrc == ANET_TYPE_F8_E4M3) {
        return tdst == ANET_TYPE_F8_E4M3 ||
            tdst == ANET_TYPE_F32 ||
            tdst == ANET_TYPE_F16 ||
            tdst == ANET_TYPE_BF16;
    }
    if (tdst == ANET_TYPE_F8_E4M3) {
        return tsrc == ANET_TYPE_F32 ||
            tsrc == ANET_TYPE_F16 ||
            tsrc == ANET_TYPE_BF16;
    }
    switch (tsrc) {
        case ANET_TYPE_F32:
            switch (tdst) {
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                case ANET_TYPE_BF16:
                case ANET_TYPE_Q8_0:
                case ANET_TYPE_Q1_0:
                case ANET_TYPE_Q2_0:
                case ANET_TYPE_Q4_0:
                case ANET_TYPE_Q4_1:
                case ANET_TYPE_Q5_0:
                case ANET_TYPE_Q5_1:
                case ANET_TYPE_IQ4_NL:
                case ANET_TYPE_TQ2_0:
                case ANET_TYPE_I32:
                    return true;
                default:
                    return false;
            }
        case ANET_TYPE_F16:
            switch (tdst) {
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                case ANET_TYPE_BF16:
                    return true;
                default:
                    return false;
            }
        case ANET_TYPE_BF16:
            switch (tdst) {
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                case ANET_TYPE_BF16:
                    return true;
                default:
                    return false;
            }
        case ANET_TYPE_Q1_0:
        case ANET_TYPE_Q2_0:
        case ANET_TYPE_Q4_0:
        case ANET_TYPE_Q4_1:
        case ANET_TYPE_Q5_0:
        case ANET_TYPE_Q5_1:
        case ANET_TYPE_Q8_0:
        case ANET_TYPE_TQ2_0:
        case ANET_TYPE_NVFP4:
            switch (tdst) {
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                    return true;
                default:
                    return false;
            }
        case ANET_TYPE_I32:
            return tdst == ANET_TYPE_F32 || tdst == ANET_TYPE_I32;
        default:
            return false;
    }
}

bool anet_metal_device_supports_op(anet_metal_device_t dev, const struct anet_tensor * op) {
    const bool has_simdgroup_mm        = dev->props.has_simdgroup_mm;
    const bool has_simdgroup_reduction = dev->props.has_simdgroup_reduction;
    const bool has_bfloat              = dev->props.has_bfloat;

    if (!has_bfloat) {
        if (op->type == ANET_TYPE_BF16) {
            return false;
        }

        for (size_t i = 0, n = 3; i < n; ++i) {
            if (op->src[i] != NULL && op->src[i]->type == ANET_TYPE_BF16) {
                return false;
            }
        }
    }

    switch (op->op) {
        case ANET_OP_SCALE:
            return anet_is_contiguous_rows(op->src[0]) && (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16);
        case ANET_OP_FILL:
        case ANET_OP_CLAMP:
            return anet_is_contiguous_rows(op->src[0]) && (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16);
        case ANET_OP_SQR:
        case ANET_OP_SQRT:
        case ANET_OP_SIN:
        case ANET_OP_COS:
        case ANET_OP_LOG:
            return anet_is_contiguous_rows(op->src[0]) && (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16);
        case ANET_OP_UNARY:
            switch (anet_get_unary_op(op)) {
                case ANET_UNARY_OP_TANH:
                case ANET_UNARY_OP_RELU:
                case ANET_UNARY_OP_SIGMOID:
                case ANET_UNARY_OP_GELU:
                case ANET_UNARY_OP_GELU_ERF:
                case ANET_UNARY_OP_GELU_QUICK:
                case ANET_UNARY_OP_SILU:
                case ANET_UNARY_OP_ELU:
                case ANET_UNARY_OP_NEG:
                case ANET_UNARY_OP_ABS:
                case ANET_UNARY_OP_SGN:
                case ANET_UNARY_OP_STEP:
                case ANET_UNARY_OP_HARDSWISH:
                case ANET_UNARY_OP_HARDSIGMOID:
                case ANET_UNARY_OP_EXP:
                case ANET_UNARY_OP_SOFTPLUS:
                case ANET_UNARY_OP_EXPM1:
                case ANET_UNARY_OP_FLOOR:
                case ANET_UNARY_OP_CEIL:
                case ANET_UNARY_OP_ROUND:
                case ANET_UNARY_OP_TRUNC:
                    return anet_is_contiguous_rows(op->src[0]) && (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16);
                case ANET_UNARY_OP_XIELU:
                    return anet_is_contiguous_rows(op->src[0]) && (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16);
                default:
                    return false;
            }
        case ANET_OP_SILU_BACK:
            return (op->src[0]->type == ANET_TYPE_F32) &&
                (op->src[1]->type == ANET_TYPE_F32) &&
                (op->type == ANET_TYPE_F32) &&
                anet_is_contiguous(op->src[0]) &&
                anet_is_contiguous(op->src[1]) &&
                anet_is_contiguous(op) &&
                anet_are_same_shape(op->src[0], op->src[1]);
        case ANET_OP_GLU:
            switch (anet_get_glu_op(op)) {
                case ANET_GLU_OP_REGLU:
                case ANET_GLU_OP_GEGLU:
                case ANET_GLU_OP_SWIGLU:
                case ANET_GLU_OP_SWIGLU_OAI:
                case ANET_GLU_OP_GEGLU_ERF:
                case ANET_GLU_OP_GEGLU_QUICK:
                case ANET_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == ANET_TYPE_BF16 &&
                            (anet_get_glu_op(op) == ANET_GLU_OP_SWIGLU_OAI || anet_get_glu_op(op) == ANET_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    return anet_is_contiguous_1(op->src[0]) && (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16);
               default:
                    return false;
            }
        case ANET_OP_NONE:
        case ANET_OP_RESHAPE:
        case ANET_OP_VIEW:
        case ANET_OP_TRANSPOSE:
        case ANET_OP_PERMUTE:
            return true;
        case ANET_OP_CONCAT:
            {
                const enum anet_type src0_type = op->src[0]->type;
                const enum anet_type src1_type = op->src[1]->type;
                if (src0_type != src1_type || src0_type != op->type) {
                    return false;
                }
                switch (src0_type) {
                    case ANET_TYPE_F32:
                    case ANET_TYPE_F16:
                    case ANET_TYPE_I8:
                    case ANET_TYPE_I16:
                    case ANET_TYPE_I32:
                    case ANET_TYPE_I64:
                        return true;
                    case ANET_TYPE_BF16:
                        return has_bfloat;
                    case ANET_TYPE_Q4_0:
                    case ANET_TYPE_Q4_1:
                    case ANET_TYPE_Q5_0:
                    case ANET_TYPE_Q5_1:
                    case ANET_TYPE_Q8_0:
                        return true;
                    default:
                        return false;
                }
            }
        case ANET_OP_ADD:
        case ANET_OP_SUB:
        case ANET_OP_MUL:
        case ANET_OP_DIV:
            if (!anet_is_contiguous_rows(op->src[0]) || !anet_is_contiguous_rows(op->src[1])) {
                return false;
            }
            if (op->src[0]->type == ANET_TYPE_F8_E4M3) {
                return op->type == ANET_TYPE_F8_E4M3 &&
                    (op->src[1]->type == ANET_TYPE_F32 ||
                     op->src[1]->type == ANET_TYPE_F16 ||
                     (op->src[1]->type == ANET_TYPE_BF16 && has_bfloat));
            }
            if (op->src[0]->type == ANET_TYPE_BF16 || op->src[1]->type == ANET_TYPE_BF16 || op->type == ANET_TYPE_BF16) {
                return op->src[0]->type == ANET_TYPE_BF16 && op->type == ANET_TYPE_BF16 &&
                    (op->src[1]->type == ANET_TYPE_BF16 || op->src[1]->type == ANET_TYPE_F32);
            }
            return op->src[0]->type == op->src[1]->type &&
                op->src[0]->type == op->type &&
                (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16);
        case ANET_OP_ADD_ID:
            return anet_is_contiguous_rows(op->src[0]) &&
                anet_is_contiguous_rows(op->src[1]) &&
                op->src[0]->type == ANET_TYPE_F32 &&
                op->src[1]->type == ANET_TYPE_F32 &&
                op->type == ANET_TYPE_F32 &&
                op->src[2]->type == ANET_TYPE_I32;
        case ANET_OP_ACC:
            return anet_is_contiguous_rows(op->src[0]) && anet_is_contiguous_rows(op->src[1]) && op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_REPEAT:
            return true;
        case ANET_OP_CONV_TRANSPOSE_1D:
            return anet_is_contiguous(op->src[0]) && anet_is_contiguous(op->src[1]) &&
                (op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_F32) &&
                op->src[1]->type == ANET_TYPE_F32 &&
                op->type == ANET_TYPE_F32;
        case ANET_OP_CONV_TRANSPOSE_2D:
            return anet_is_contiguous(op->src[0]) && anet_is_contiguous(op->src[1]) &&
                (op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_F32) &&
                op->src[1]->type == ANET_TYPE_F32 &&
                op->type == ANET_TYPE_F32;
        case ANET_OP_COL2IM_1D:
            return (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16) &&
                op->type == op->src[0]->type &&
                anet_is_contiguous(op->src[0]) &&
                anet_is_contiguous(op);
        case ANET_OP_CONV_3D:
            return anet_is_contiguous(op->src[0]) &&
                   anet_is_contiguous(op->src[1]) &&
                   (op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_F32) &&
                   op->src[1]->type == ANET_TYPE_F32;
        case ANET_OP_SUM:
            return has_simdgroup_reduction && op->src[0]->type == ANET_TYPE_F32 && anet_is_contiguous(op->src[0]);
        case ANET_OP_TRI:
            return anet_is_contiguous_rows(op->src[0]);
        case ANET_OP_SUM_ROWS:
        case ANET_OP_CUMSUM:
        case ANET_OP_MEAN:
        case ANET_OP_SOFT_MAX:
        case ANET_OP_L2_NORM:
            return has_simdgroup_reduction && op->src[0]->type == ANET_TYPE_F32 && (anet_is_contiguous_rows(op->src[0]));
        case ANET_OP_GROUP_NORM:
            return has_simdgroup_reduction &&
                op->src[0]->type == ANET_TYPE_F32 &&
                op->type == ANET_TYPE_F32 &&
                anet_is_contiguous_rows(op->src[0]);
        case ANET_OP_COUNT_EQUAL:
            return has_simdgroup_reduction &&
                op->src[0]->type == ANET_TYPE_I32 &&
                op->src[1]->type == ANET_TYPE_I32 &&
                op->type == ANET_TYPE_I64;
        case ANET_OP_ARGMAX:
            return has_simdgroup_reduction && op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_NORM:
            return has_simdgroup_reduction && op->src[0]->type == ANET_TYPE_F32 && (anet_is_contiguous_rows(op->src[0]));
        case ANET_OP_RMS_NORM:
            return has_simdgroup_reduction && (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_BF16) &&
                   op->type == op->src[0]->type && (anet_is_contiguous_rows(op->src[0]));
        case ANET_OP_ROPE:
        case ANET_OP_ROPE_BACK:
            return anet_rope_get_truncate(op) &&
                (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16) &&
                op->type == op->src[0]->type;
        case ANET_OP_IM2COL:
            return anet_is_contiguous(op->src[1]) && op->src[1]->type == ANET_TYPE_F32 && (op->type == ANET_TYPE_F16 || op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_BF16);
        case ANET_OP_CONV_2D:
            return anet_is_contiguous(op->src[0]) &&
                   op->src[1]->type == ANET_TYPE_F32 &&
                   op->type == ANET_TYPE_F32 &&
                   (op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_F32);
        case ANET_OP_CONV_2D_DW:
            return op->src[1]->type == ANET_TYPE_F32 &&
                   op->type == ANET_TYPE_F32 &&
                   (op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16 || op->src[0]->type == ANET_TYPE_F32);
        case ANET_OP_UPSCALE:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_POOL_1D:
            return anet_is_contiguous(op->src[0]) && op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_POOL_2D:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_PAD:
        case ANET_OP_PAD_REFLECT_1D:
        case ANET_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_LEAKY_RELU:
            return op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16;
        case ANET_OP_ARGSORT:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_TOP_K:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_ARANGE:
            return true;
        case ANET_OP_ROLL:
            return op->src[0]->type == ANET_TYPE_F32 && anet_is_contiguous(op->src[0]);
        case ANET_OP_FLASH_ATTN_EXT:
            if (anet_flash_attn_ext_has_bias(op)) {
                return false;
            }
            // K/V row lists (anet_flash_attn_ext_rows): one list of cache rows per q slice
            if (op->src[5] != NULL) {
                const struct anet_tensor * kv_rows = op->src[5];

                if (kv_rows->type != ANET_TYPE_I32 ||
                    !anet_is_contiguous(kv_rows) ||
                    kv_rows->ne[2] != 1 || kv_rows->ne[3] != 1 ||
                    kv_rows->ne[1] != op->src[0]->ne[3] ||
                    !op->src[3] || op->src[1]->ne[3] != 1 || op->src[2]->ne[3] != 1) {
                    return false;
                }

                // the non-vec kernels attend over a contiguous copy of the referenced rows:
                // - F16/BF16/F8_E4M3 K/V is gathered directly in the K/V cache type
                // - quantized K/V is first dequantized with kernel_flash_attn_ext_kv_*_f16
                // - other types keep attending to the whole cache (dense mask)
                switch (op->src[1]->type) {
                    case ANET_TYPE_F16:
                    case ANET_TYPE_F8_E4M3:
                    case ANET_TYPE_Q4_0:
                    case ANET_TYPE_Q4_1:
                    case ANET_TYPE_Q5_0:
                    case ANET_TYPE_Q5_1:
                    case ANET_TYPE_Q8_0:
                        break;
                    case ANET_TYPE_BF16:
                        if (!has_bfloat) {
                            return false;
                        }
                        break;
                    default:
                        return false;
                }

                // the row gather copies 4 values at a time
                if (op->src[2]->ne[0] % 4 != 0) {
                    return false;
                }
            }
            // for new head sizes, add checks here
            if (op->src[0]->ne[0] != 32 &&
                op->src[0]->ne[0] != 40 &&
                op->src[0]->ne[0] != 48 &&
                op->src[0]->ne[0] != 64 &&
                op->src[0]->ne[0] != 72 &&
                op->src[0]->ne[0] != 80 &&
                op->src[0]->ne[0] != 96 &&
                op->src[0]->ne[0] != 112 &&
                op->src[0]->ne[0] != 128 &&
                op->src[0]->ne[0] != 192 &&
                op->src[0]->ne[0] != 256 &&
                op->src[0]->ne[0] != 320 &&
                op->src[0]->ne[0] != 512 &&
                op->src[0]->ne[0] != 576) {
                return false;
            }
            // the kernels exist for K == V and for these K > V pairs only
            if (op->src[1]->ne[0] != op->src[2]->ne[0] &&
                !(op->src[1]->ne[0] ==  96 && op->src[2]->ne[0] ==  64) &&
                !(op->src[1]->ne[0] == 128 && op->src[2]->ne[0] ==  96) &&
                !(op->src[1]->ne[0] == 192 && op->src[2]->ne[0] == 128) &&
                !(op->src[1]->ne[0] == 320 && op->src[2]->ne[0] == 256) &&
                !(op->src[1]->ne[0] == 576 && op->src[2]->ne[0] == 512)) {
                return false;
            }
            if (op->src[1]->type != op->src[2]->type) {
                return false;
            }
            switch (op->src[1]->type) {
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                case ANET_TYPE_Q8_0:
                case ANET_TYPE_Q4_0:
                case ANET_TYPE_Q4_1:
                case ANET_TYPE_Q5_0:
                case ANET_TYPE_Q5_1:
                    break;
                case ANET_TYPE_F8_E4M3:
                    if (op->src[1]->ne[0] % 32 != 0 || op->src[2]->ne[0] % 32 != 0) {
                        return false;
                    }
                    break;
                case ANET_TYPE_BF16:
                    if (!has_bfloat) {
                        return false;
                    }
                    break;
                default:
                    return false;
            }
            return has_simdgroup_mm; // TODO: over-restricted for vec-kernels
        case ANET_OP_LIGHTNING_INDEXER:
            if (op->src[0]->ne[0] != OP_LIGHTNING_INDEXER_DK) {
                return false;
            }
            if (!has_simdgroup_mm ||
                op->src[0]->type != ANET_TYPE_F32 ||
                op->src[2]->type != ANET_TYPE_F32 ||
                op->src[3]->type != ANET_TYPE_F16 ||
                op->type         != ANET_TYPE_F32 ||
                !anet_is_contiguous_rows(op->src[0]) ||
                !anet_is_contiguous_rows(op->src[1]) ||
                !anet_is_contiguous_rows(op->src[2]) ||
                !anet_is_contiguous_rows(op->src[3])) {
                return false;
            }
            switch (op->src[1]->type) {
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                case ANET_TYPE_Q4_0:
                case ANET_TYPE_Q4_1:
                case ANET_TYPE_Q5_0:
                case ANET_TYPE_Q5_1:
                case ANET_TYPE_Q8_0:
                case ANET_TYPE_F8_E4M3:
                    return true;
                case ANET_TYPE_BF16:
                    return has_bfloat;
                default:
                    return false;
            }
        case ANET_OP_DSV4_HC_COMB:
            return has_simdgroup_reduction &&
                op->src[0]->type == ANET_TYPE_F32 &&
                op->src[1]->type == ANET_TYPE_F32 &&
                op->src[2]->type == ANET_TYPE_F32 &&
                op->type         == ANET_TYPE_F32 &&
                op->src[0]->ne[0] == 24 &&
                op->src[1]->ne[0] >= 3 &&
                op->src[2]->ne[0] == 24 &&
                anet_is_contiguous_rows(op->src[0]) &&
                anet_is_contiguous_rows(op->src[1]) &&
                anet_is_contiguous_rows(op->src[2]);
        case ANET_OP_DSV4_HC_PRE:
            return has_simdgroup_reduction &&
                op->src[0]->type == ANET_TYPE_F32 &&
                op->src[1]->type == ANET_TYPE_F32 &&
                op->type         == ANET_TYPE_F32 &&
                anet_is_contiguous_rows(op->src[0]) &&
                anet_is_contiguous_rows(op->src[1]);
        case ANET_OP_DSV4_HC_POST:
            return has_simdgroup_reduction &&
                op->src[0]->type == ANET_TYPE_F32 &&
                op->src[1]->type == ANET_TYPE_F32 &&
                op->src[2]->type == ANET_TYPE_F32 &&
                (op->src[3] == NULL || op->src[3]->type == ANET_TYPE_F32) &&
                op->type         == ANET_TYPE_F32 &&
                op->src[1]->ne[1] == 4 &&
                op->src[2]->ne[0] == 4 &&
                (op->src[3] == NULL || (op->src[3]->ne[0] == 4 && op->src[3]->ne[1] == 4)) &&
                anet_is_contiguous_rows(op->src[0]) &&
                anet_is_contiguous_rows(op->src[1]) &&
                anet_is_contiguous_rows(op->src[2]) &&
                (op->src[3] == NULL || anet_is_contiguous_rows(op->src[3]));
        case ANET_OP_TOP_K_MASK:
            return (op->type == ANET_TYPE_F16 || op->type == ANET_TYPE_F32) &&
                op->src[0]->type == op->type &&
                op->src[0]->nb[0] == anet_type_size(op->src[0]->type) &&
                op->nb[0] == anet_type_size(op->type) &&
                op->src[1]->type == ANET_TYPE_I32 &&
                (op->src[2] == NULL || op->src[2]->type == ANET_TYPE_F32) &&
                (op->src[3] == NULL || op->src[3]->type == ANET_TYPE_I32) &&
                (op->src[4] == NULL || op->src[4]->type == ANET_TYPE_I32);
        case ANET_OP_SSM_SCAN:
            return has_simdgroup_reduction;
        case ANET_OP_SSM_CONV:
            return has_simdgroup_reduction && op->src[0]->type == ANET_TYPE_F32 && op->src[1]->type == ANET_TYPE_F32;
        case ANET_OP_RWKV_WKV6:
        case ANET_OP_RWKV_WKV7:
            return true;
        case ANET_OP_GATED_DELTA_NET:
            return has_simdgroup_reduction && op->src[0]->type == ANET_TYPE_F32 && op->src[2]->ne[0] % 32 == 0;
        case ANET_OP_SOLVE_TRI:
            return has_simdgroup_reduction && op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_MUL_MAT:
            if (op->type != ANET_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!anet_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == ANET_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            // the FWHT kernels read an F16 source directly; every other F16 src1 path
            // still goes through anet_metal_supports_mul_mat_op
            if (op->src[0]->type == ANET_TYPE_F32 && op->src[1]->type == ANET_TYPE_F16 &&
                anet_metal_op_mul_mat_use_fwht(op, dev->props.max_theadgroup_memory_size)) {
                return has_simdgroup_reduction;
            }
            return anet_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, true,
                    anet_metal_op_mul_mat_use_mm(op, has_simdgroup_mm));
        case ANET_OP_MUL_MAT_ID:
            if (op->type != ANET_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!anet_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == ANET_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            return anet_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, false,
                    anet_metal_op_mul_mat_id_use_mm(op, has_simdgroup_mm));
        case ANET_OP_CPY:
        case ANET_OP_DUP:
        case ANET_OP_CONT:
            return anet_metal_supports_cpy_type(op->src[0]->type, op->type);
        case ANET_OP_SET:
            return anet_metal_supports_cpy_type(op->src[0]->type, op->type) &&
                   anet_metal_supports_cpy_type(op->src[1]->type, op->type);
        case ANET_OP_GET_ROWS:
            return op->src[0]->type != ANET_TYPE_TQ1_0 &&
                   op->src[0]->type != ANET_TYPE_PTQ1_0;
        case ANET_OP_SET_ROWS:
            {
                if (op->src[0]->type == ANET_TYPE_F16) {
                    return op->type == ANET_TYPE_F16 ||
                        op->type == ANET_TYPE_F8_E4M3;
                }

                if (op->src[0]->type == ANET_TYPE_BF16) {
                    switch (op->type) {
                        case ANET_TYPE_F32:
                        case ANET_TYPE_F16:
                        case ANET_TYPE_BF16:
                        case ANET_TYPE_F8_E4M3:
                        case ANET_TYPE_Q8_0:
                        case ANET_TYPE_Q4_0:
                        case ANET_TYPE_Q4_1:
                        case ANET_TYPE_Q5_0:
                        case ANET_TYPE_Q5_1:
                        case ANET_TYPE_IQ4_NL:
                            return true;
                        default:
                            return false;
                    }
                }

                if (op->src[0]->type != ANET_TYPE_F32) {
                    return false;
                }

                switch (op->type) {
                    case ANET_TYPE_F32:
                    case ANET_TYPE_F16:
                    case ANET_TYPE_BF16:
                    case ANET_TYPE_F8_E4M3:
                    case ANET_TYPE_Q8_0:
                    case ANET_TYPE_Q4_0:
                    case ANET_TYPE_Q4_1:
                    case ANET_TYPE_Q5_0:
                    case ANET_TYPE_Q5_1:
                    case ANET_TYPE_IQ4_NL:
                    case ANET_TYPE_TQ2_0:
                        return true;
                    default:
                        return false;
                };
            }
        case ANET_OP_DIAG:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_OPT_STEP_ADAMW:
        case ANET_OP_OPT_STEP_SGD:
            {
                for (int i = 0; i < ANET_MAX_SRC && op->src[i]; ++i) {
                    if (op->src[i]->type != ANET_TYPE_F32) {
                        return false;
                    }
                }
                return has_simdgroup_reduction;
            }
        default:
            return false;
    }
}

const struct anet_metal_device_props * anet_metal_device_get_props(anet_metal_device_t dev) {
    return &dev->props;
}

static void anet_metal_device_disable_tensor(anet_metal_device_t dev) {
    dev->props.has_tensor = false;
}

struct anet_metal_fusion_info * anet_metal_device_get_fusion_info(anet_metal_device_t dev) {
    return dev->finfo;
}

//
// device buffers
//

// max memory buffers that can be mapped to the device
#define ANET_METAL_MAX_BUFFERS 64

struct anet_metal_buffer_wrapper {
    void   * data;
    size_t   size;

    id<MTLBuffer> metal;
};

struct anet_metal_buffer {
    void * all_data;
    size_t all_size;

    // if false, the Metal buffer data is allocated in private GPU memory and is not shared with the host
    bool is_shared;
    bool owned;

    // multiple buffers are used only to avoid the maximum buffer size limitation when using mmap
    int n_buffers;
    struct anet_metal_buffer_wrapper buffers[ANET_METAL_MAX_BUFFERS];

    bool use_residency_sets;

    // optional MTLResidencySet
    // note: cannot use explicitly "id<MTLResidencySet>" here because it is not available on certain OSes
    id rset;

    // pointers to global device
    anet_metal_device_t dev;
};

static void anet_metal_log_allocated_size(id<MTLDevice> device, size_t size_aligned) {
#ifndef ANET_METAL_NDEBUG
#if TARGET_OS_OSX || (TARGET_OS_IOS && __clang_major__ >= 15)
    if (@available(macOS 10.12, iOS 16.0, *)) {
        ANET_LOG_DEBUG("%s: allocated buffer, size = %8.2f MiB, (%8.2f / %8.2f)\n",
                __func__,
                size_aligned / 1024.0 / 1024.0,
                device.currentAllocatedSize / 1024.0 / 1024.0,
                device.recommendedMaxWorkingSetSize / 1024.0 / 1024.0);

        if (device.currentAllocatedSize > device.recommendedMaxWorkingSetSize) {
            ANET_LOG_WARN("%s: warning: current allocated size is greater than the recommended max working set size\n", __func__);
        }
    } else {
        ANET_LOG_INFO("%s: allocated buffer, size = %8.2f MiB, (%8.2f)\n",
                __func__,
                size_aligned / 1024.0 / 1024.0,
                device.currentAllocatedSize / 1024.0 / 1024.0);
    }
#endif
#endif
    ANET_UNUSED(device);
    ANET_UNUSED(size_aligned);
}

// rset init
static bool anet_metal_buffer_rset_init(anet_metal_buffer_t buf) {
    buf->rset = nil;

    if (!buf->use_residency_sets) {
        return true;
    }

#if defined(ANET_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"anet_metal";
        desc.initialCapacity = buf->n_buffers;

        NSError * error;
        buf->rset = [buf->dev->mtl_device newResidencySetWithDescriptor:desc error:&error];
        if (error) {
            ANET_LOG_ERROR("%s: error: %s\n", __func__, [[error description] UTF8String]);
            [desc release];
            return false;
        }

        [desc release];

        for (int i = 0; i < buf->n_buffers; i++) {
            [buf->rset addAllocation:buf->buffers[i].metal];
        }

        [buf->rset commit];
        [buf->rset requestResidency];

        return true;
    }
#endif

    return true;
}

// rset free
static void anet_metal_buffer_rset_free(anet_metal_buffer_t buf) {
#if defined(ANET_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (buf->rset) {
            [buf->rset endResidency];
            [buf->rset removeAllAllocations];
            [buf->rset commit];
            [buf->rset release];
        }
    }
#else
    ANET_UNUSED(buf);
#endif
}

static void * anet_metal_host_malloc(size_t n) {
    void * data = NULL;

    kern_return_t err = vm_allocate((vm_map_t) mach_task_self(), (void *) &data, n, VM_FLAGS_ANYWHERE);
    if (err != KERN_SUCCESS) {
        ANET_LOG_ERROR("%s: error: vm_allocate failed\n", __func__);
        return NULL;
    }

    return data;
}

anet_metal_buffer_t anet_metal_buffer_init(anet_metal_device_t dev, size_t size, bool shared) {
    anet_metal_buffer_t res = calloc(1, sizeof(struct anet_metal_buffer));

    res->dev = dev;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct anet_metal_device_props * props_dev = anet_metal_device_get_props(dev);

    shared = shared && props_dev->use_shared_buffers;

    // allocate shared buffer if the device supports it and it is required by the buffer type
    if (shared) {
        res->all_data = anet_metal_host_malloc(size_aligned);
        res->is_shared = true;
    } else {
        // use virtual address
        res->all_data = (void *) atomic_fetch_add_explicit(&dev->addr_virt, size_aligned, memory_order_relaxed);
        res->is_shared = false;
    }
    res->all_size = size_aligned;

    res->owned = true;

    res->n_buffers = 1;

    if (res->all_data != NULL) {
        res->buffers[0].size  = size;
        res->buffers[0].metal = nil;

        if (size_aligned > 0) {
            if (props_dev->use_shared_buffers && shared) {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:res->all_data
                                                                  length:size_aligned
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
            } else {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithLength:size_aligned options:MTLResourceStorageModePrivate];
            }
        }

        res->buffers[0].data = res->all_data;
    }

    if (size_aligned > 0 && (res->all_data == NULL || res->buffers[0].metal == nil)) {
        ANET_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
        free(res);
        return NULL;
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!anet_metal_buffer_rset_init(res)) {
        ANET_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        free(res);
        return NULL;
    }

    anet_metal_device_rsets_add(dev, res->rset);

    //anet_metal_log_allocated_size(device, size_aligned);

    return res;
}

anet_metal_buffer_t anet_metal_buffer_map(anet_metal_device_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    anet_metal_buffer_t res = calloc(1, sizeof(struct anet_metal_buffer));

    res->dev = dev;

    res->all_data = ptr;
    res->all_size = size;

    res->is_shared = true;
    res->owned = false;

    res->n_buffers = 0;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    // page-align the data ptr
    {
        const uintptr_t offs = (uintptr_t) ptr % size_page;
        ptr  = (void *) ((char *) ptr - offs);
        size += offs;
    }

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct anet_metal_device_props * props_dev = anet_metal_device_get_props(dev);

    // the buffer fits into the max buffer size allowed by the device
    if (size_aligned <= props_dev->max_buffer_size) {
        res->buffers[res->n_buffers].data  = ptr;
        res->buffers[res->n_buffers].size  = size;
        res->buffers[res->n_buffers].metal = nil;

        if (size_aligned > 0) {
            res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:ptr length:size_aligned options:MTLResourceStorageModeShared deallocator:nil];

            if (res->buffers[res->n_buffers].metal == nil) {
                ANET_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
                free(res);
                return NULL;
            }
        }

        anet_metal_log_allocated_size(res->dev->mtl_device, size_aligned);

        ++res->n_buffers;
    } else {
        // this overlap between the views will guarantee that the tensor with the maximum size will fully fit into
        // one of the views
        const size_t size_ovlp = ((max_tensor_size + size_page - 1) / size_page + 1) * size_page; // round-up 2 pages just in case
        const size_t size_step = props_dev->max_buffer_size - size_ovlp;
        const size_t size_view = props_dev->max_buffer_size;

        for (size_t i = 0; i < size; i += size_step) {
            const size_t size_step_aligned = (i + size_view <= size) ? size_view : (size_aligned - i);

            res->buffers[res->n_buffers].data  = (void *) ((uint8_t *) ptr + i);
            res->buffers[res->n_buffers].size  = size_step_aligned;
            res->buffers[res->n_buffers].metal = nil;

            if (size_step_aligned > 0) {
                res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:(void *) ((uint8_t *) ptr + i) length:size_step_aligned options:MTLResourceStorageModeShared deallocator:nil];

                if (res->buffers[res->n_buffers].metal == nil) {
                    ANET_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_step_aligned / 1024.0 / 1024.0);
                    free(res);
                    return NULL;
                }
            }

            anet_metal_log_allocated_size(res->dev->mtl_device, size_step_aligned);

            if (i + size_step < size) {
                ANET_LOG_INFO("\n");
            }

            ++res->n_buffers;
        }
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!anet_metal_buffer_rset_init(res)) {
        ANET_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        free(res);
        return NULL;
    }

    anet_metal_device_rsets_add(dev, res->rset);

    return res;
}

void anet_metal_buffer_free(anet_metal_buffer_t buf) {
    @autoreleasepool {
        anet_metal_device_rsets_rm(buf->dev, buf->rset);

        for (int i = 0; i < buf->n_buffers; i++) {
            [buf->buffers[i].metal release];
        }

        anet_metal_buffer_rset_free(buf);
    }

    if (buf->is_shared && buf->owned) {
        vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)buf->all_data, buf->all_size);
    }

    free(buf);
}

void * anet_metal_buffer_get_base(anet_metal_buffer_t buf) {
    return buf->all_data;
}

bool anet_metal_buffer_is_shared(anet_metal_buffer_t buf) {
    return buf->is_shared;
}

void anet_metal_buffer_memset_tensor(anet_metal_buffer_t buf, struct anet_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (buf->is_shared) {
        memset((char *) tensor->data + offset, value, size);
        return;
    }

    @autoreleasepool {
        // dst
        struct anet_metal_buffer_id bid_dst = anet_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:bid_dst.metal
                          range:NSMakeRange(bid_dst.offs, size)
                          value:value];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }
}

void anet_metal_buffer_set_tensor(anet_metal_buffer_t buf, struct anet_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    @autoreleasepool {
        // src
        void * data_ptr = (void *)(uintptr_t) data; // "const cast" the src data
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        ANET_ASSERT(buf_src);

        // dst
        struct anet_metal_buffer_id bid_dst = anet_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        // note: for experimentation purposes, here we use a semaphore to wait for the copy to complete
        //       this is alternative to waitUntilCompleted, which should be faster, but don't seem to make much difference
        dispatch_semaphore_t completion_semaphore = dispatch_semaphore_create(0);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:buf_src
                       sourceOffset:0
                           toBuffer:bid_dst.metal
                  destinationOffset:bid_dst.offs
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                             // TODO: can check for errors here
            ANET_UNUSED(cb);

            dispatch_semaphore_signal(completion_semaphore);
        }];

        [cmd_buf commit];

        dispatch_semaphore_wait(completion_semaphore, DISPATCH_TIME_FOREVER);
        dispatch_release(completion_semaphore);

        //[cmd_buf waitUntilCompleted];

        [buf_src release];
    }
}

void anet_metal_buffer_get_tensor(anet_metal_buffer_t buf, const struct anet_tensor * tensor, void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy(data, (const char *) tensor->data + offset, size);
        return;
    }

    @autoreleasepool {
        // src
        struct anet_metal_buffer_id bid_src = anet_metal_buffer_get_id(buf, tensor);
        bid_src.offs += offset;

        // dst
        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:data
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        ANET_ASSERT(buf_dst);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:bid_src.metal
                       sourceOffset:bid_src.offs
                           toBuffer:buf_dst
                  destinationOffset:0
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_dst release];
    }
}

static bool anet_metal_buffer_data_span(const void * const * data, const size_t * sizes, size_t n_tensors, uintptr_t * min_data, uintptr_t * max_data) {
    bool found = false;

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }

        const uintptr_t start = (uintptr_t) data[i];
        const uintptr_t end   = start + sizes[i];
        if (!found) {
            *min_data = start;
            *max_data = end;
            found = true;
        } else {
            if (start < *min_data) {
                *min_data = start;
            }
            if (end > *max_data) {
                *max_data = end;
            }
        }
    }

    return found;
}

void anet_metal_buffer_set_tensor_n(anet_metal_buffer_t buf, struct anet_tensor * const * tensors, const void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!anet_metal_buffer_data_span(data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        void * data_ptr = (void *) min_data;
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        ANET_ASSERT(buf_src);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                anet_backend_buffer_t tensor_buf_anet = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                anet_metal_buffer_t tensor_buf = (anet_metal_buffer_t) tensor_buf_anet->context;
                struct anet_metal_buffer_id bid_dst = anet_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_dst.offs += offsets[i];

                [encoder copyFromBuffer:buf_src
                           sourceOffset:(uintptr_t) data[i] - min_data
                               toBuffer:bid_dst.metal
                      destinationOffset:bid_dst.offs
                                   size:sizes[i]];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_src release];
    }
}

void anet_metal_buffer_get_tensor_n(anet_metal_buffer_t buf, const struct anet_tensor * const * tensors, void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy(data[i], (const char *) tensors[i]->data + offsets[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!anet_metal_buffer_data_span((const void * const *) data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:(void *) min_data
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        ANET_ASSERT(buf_dst);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                anet_backend_buffer_t tensor_buf_anet = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                anet_metal_buffer_t tensor_buf = (anet_metal_buffer_t) tensor_buf_anet->context;
                struct anet_metal_buffer_id bid_src = anet_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_src.offs += offsets[i];

                [encoder copyFromBuffer:bid_src.metal
                           sourceOffset:bid_src.offs
                               toBuffer:buf_dst
                      destinationOffset:(uintptr_t) data[i] - min_data
                                   size:sizes[i]];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_dst release];
    }
}

bool anet_metal_buffer_cpy_tensor(anet_metal_buffer_t buf_dst, const struct anet_tensor * src, struct anet_tensor * dst) {
    anet_metal_buffer_t buf_src = (anet_metal_buffer_t)src->buffer->context;

    const size_t size = anet_nbytes(src);

    // if both buffers are shared, we can use memcpy directly
    if (buf_dst->is_shared && buf_src->is_shared) {
        memcpy(dst->data, src->data, size);
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    @autoreleasepool {
        struct anet_metal_buffer_id bid_src = anet_metal_buffer_get_id(buf_src, src);
        struct anet_metal_buffer_id bid_dst = anet_metal_buffer_get_id(buf_dst, dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandBuffer> cmd_buf = [buf_dst->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:bid_src.metal
                       sourceOffset:bid_src.offs
                           toBuffer:bid_dst.metal
                  destinationOffset:bid_dst.offs
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }

    return true;
}

bool anet_metal_buffer_cpy_tensor_n(anet_metal_buffer_t buf_dst, const struct anet_tensor * const * srcs, struct anet_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return true;
    }

    bool all_shared = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        anet_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        anet_metal_buffer_t buf_src = (anet_metal_buffer_t) src_buf->context;
        if (!buf_dst->is_shared || !buf_src->is_shared) {
            all_shared = false;
            break;
        }
    }

    if (all_shared) {
        for (size_t i = 0; i < n_tensors; ++i) {
            memcpy(dsts[i]->data, srcs[i]->data, anet_nbytes(srcs[i]));
        }
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    @autoreleasepool {
        struct anet_metal_buffer_id * bid_srcs = malloc(n_tensors * sizeof(struct anet_metal_buffer_id));
        struct anet_metal_buffer_id * bid_dsts = malloc(n_tensors * sizeof(struct anet_metal_buffer_id));

        for (size_t i = 0; i < n_tensors; ++i) {
            anet_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
            anet_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
            anet_metal_buffer_t buf_src = (anet_metal_buffer_t) src_buf->context;
            anet_metal_buffer_t buf_dst_i = (anet_metal_buffer_t) dst_buf->context;
            bid_srcs[i] = anet_metal_buffer_get_id(buf_src, srcs[i]);
            bid_dsts[i] = anet_metal_buffer_get_id(buf_dst_i, dsts[i]);

            if (bid_srcs[i].metal == nil || bid_dsts[i].metal == nil) {
                free(bid_srcs);
                free(bid_dsts);
                return false;
            }
        }

        id<MTLCommandBuffer> cmd_buf = [buf_dst->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; ++i) {
                [encoder copyFromBuffer:bid_srcs[i].metal
                           sourceOffset:bid_srcs[i].offs
                               toBuffer:bid_dsts[i].metal
                      destinationOffset:bid_dsts[i].offs
                                   size:anet_nbytes(srcs[i])];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        free(bid_srcs);
        free(bid_dsts);
    }

    return true;
}

void anet_metal_buffer_clear(anet_metal_buffer_t buf, uint8_t value) {
    if (buf->is_shared) {
        memset(buf->all_data, value, buf->all_size);
        return;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:buf->buffers[0].metal
                          range:NSMakeRange(0, buf->buffers[0].size)
                          value:value];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }
}

struct anet_metal_buffer_id anet_metal_buffer_get_id(anet_metal_buffer_t buf, const struct anet_tensor * t) {
    struct anet_metal_buffer_id res = { nil, 0 };

    const int64_t tsize = anet_nbytes(t);

    // find the view that contains the tensor fully
    for (int i = 0; i < buf->n_buffers; ++i) {
        const int64_t ioffs = (int64_t) t->data - (int64_t) buf->buffers[i].data;

        //ANET_LOG_INFO("ioffs = %10ld, tsize = %10ld, sum = %10ld, buf->buffers[%d].size = %10ld\n", ioffs, tsize, ioffs + tsize, i, buf->buffers[i].size);
        if (ioffs >= 0 && ioffs + tsize <= (int64_t) buf->buffers[i].size) {
            res.metal = buf->buffers[i].metal;
            res.offs  = (size_t) ioffs;

            //ANET_LOG_INFO("%s: tensor '%16s', offs = %8ld\n", __func__, t->name, *offs);

            return res;
        }
    }

    ANET_LOG_ERROR("%s: error: tensor '%s' buffer is nil\n", __func__, t->name);

    return res;
}
