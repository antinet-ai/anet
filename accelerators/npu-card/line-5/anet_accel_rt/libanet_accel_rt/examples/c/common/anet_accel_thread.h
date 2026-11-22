/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_thread.h
 * Common threads related functions, for linux and windows
 **/

#ifndef _ANET_ACCEL_THREAD_H_
#define _ANET_ACCEL_THREAD_H_

#include "anet_accel/anet_accel_rt.h"

#if defined(__unix__)

#include <pthread.h>
#include <unistd.h>
#include <stdatomic.h>

typedef pthread_t anet_accel_thread;
typedef void* thread_return_type;
typedef atomic_int anet_accel_atomic_int;

#define MICROSECONDS_PER_MILLISECOND (1000)

anet_accel_status anet_accel_create_thread(thread_return_type(*func_ptr)(void*), void* args, anet_accel_thread *thread_out)
{
    int creation_results = pthread_create(thread_out, NULL, func_ptr, args);
    if (0 != creation_results) {
        return ANET_ACCEL_INTERNAL_FAILURE;
    }
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status anet_accel_join_thread(anet_accel_thread *thread)
{
    uintptr_t join_results = 0;
    int err = pthread_join(*thread, (void*)&join_results);
    if (0 != err) {
        return ANET_ACCEL_INTERNAL_FAILURE;
    }
    return (anet_accel_status)join_results;
}

void anet_accel_atomic_init(anet_accel_atomic_int *atomic, int value)
{
    atomic_init(atomic, value);
}

int anet_accel_atomic_load(anet_accel_atomic_int *atomic)
{
    return atomic_load(atomic);
}

int anet_accel_atomic_fetch_add(anet_accel_atomic_int *atomic, int value)
{
    return atomic_fetch_add(atomic, value);
}

void anet_accel_atomic_increment(anet_accel_atomic_int *atomic)
{
    atomic_fetch_add(atomic, 1);
}

void anet_accel_atomic_store(anet_accel_atomic_int *atomic, int value)
{
    atomic_store(atomic, value);
}

#elif defined _WIN32 // __unix__

#include <winnt.h>              // HANDLE, DWORD, LONG, INFINITE
#include <synchapi.h>           // WaitForSingleObject
#include <processthreadsapi.h>  // CreateThread, GetExitCodeThread
#include <handleapi.h>          // CloseHandle
#include <winbase.h>            // Interlocked* APIs
typedef HANDLE anet_accel_thread;
typedef DWORD thread_return_type;
typedef LONG anet_accel_atomic_int;

anet_accel_status anet_accel_create_thread(thread_return_type(func_ptr)(void*), void* args, anet_accel_thread *thread_out)
{
    *thread_out = CreateThread(NULL, 0, func_ptr, args, 0, NULL);
    if (NULL == *thread_out) {
        return ANET_ACCEL_INTERNAL_FAILURE;
    }
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status anet_accel_join_thread(anet_accel_thread *thread)
{
    DWORD result;

    WaitForSingleObject(*thread, INFINITE);
    if (!GetExitCodeThread(*thread, &result)) {
        return ANET_ACCEL_INTERNAL_FAILURE;
    }
    CloseHandle(*thread);
    return (anet_accel_status)result;
}

void anet_accel_atomic_init(anet_accel_atomic_int *atomic, int value)
{
    InterlockedExchange(atomic, (LONG)value);
}

int anet_accel_atomic_load(anet_accel_atomic_int *atomic)
{
    return InterlockedExchangeAdd(atomic, (LONG)0);
}

int anet_accel_atomic_fetch_add(anet_accel_atomic_int *atomic, int value)
{
    return InterlockedExchangeAdd(atomic, (LONG)value);
}

void anet_accel_atomic_increment(anet_accel_atomic_int *atomic)
{
    InterlockedIncrement(atomic);
}

void anet_accel_atomic_store(anet_accel_atomic_int *atomic, int value)
{
    InterlockedExchange(atomic, value);
}


#endif

#endif /* _ANET_ACCEL_THREAD_H_ */
