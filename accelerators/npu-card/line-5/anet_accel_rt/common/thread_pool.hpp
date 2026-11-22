/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file thread_pool.hpp
 * @brief Implementation of thread pool that uses async threads
 **/

#ifndef _THREAD_POOL_HPP_
#define _THREAD_POOL_HPP_

#include "async_thread.hpp"

namespace anet_accel_rt {

class AnetAccelThreadPool {
public:
    AnetAccelThreadPool(size_t num_worker_threads) : m_num_threads(num_worker_threads), m_kill_threads(false) {
        auto shutdown_event = Event::create_shared(Event::State::not_signalled).release();

        for (size_t i = 0; i < num_worker_threads; i++) {
            m_threads.emplace_back(std::make_unique<AsyncThread<anet_accel_status>>(
            [this]() -> anet_accel_status {
                while(true) {
                    std::function<anet_accel_status()> func;
                    {
                        std::unique_lock<std::mutex> lock(m_mutex);
                        m_cv.wait(lock, [this](){ return (m_kill_threads || !m_queue.empty()); });
                        if (m_kill_threads && m_queue.empty()) {
                            return ANET_ACCEL_SUCCESS;
                        }
                        func = std::move(m_queue.front());
                        m_queue.pop();
                    }

                    anet_accel_status status = func();
                    if (ANET_ACCEL_SUCCESS != status) {
                        LOGGER__ERROR("thread failed with status {}");
                    }
               }
            }
        ));
        }
    }

    AnetAccelThreadPool(const AnetAccelThreadPool &) = delete;
    AnetAccelThreadPool(AnetAccelThreadPool &&other) = delete;
    AnetAccelThreadPool& operator=(const AnetAccelThreadPool&) = delete;
    AnetAccelThreadPool& operator=(AnetAccelThreadPool &&) = delete;

    template<class F, class... Args>
    void add_job(F&& func, Args&&... args) {
        auto job = std::bind(std::forward<F>(func), std::forward<Args>(args)...);
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            if (m_kill_threads) {
                LOGGER__ERROR("Cannot add jobs after threadpool has been terminated");
                return;
            }
            m_queue.emplace(job);
        }
        m_cv.notify_one();
    }

    ~AnetAccelThreadPool() {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_kill_threads = true;
        }
        m_cv.notify_all();
        for (size_t i = 0; i < m_num_threads; i++) {
            AsyncThreadPtr<anet_accel_status> thread = std::move(m_threads[i]);
            thread->get();
        }
    }

private:
    size_t m_num_threads;
    std::vector<AsyncThreadPtr<anet_accel_status>> m_threads;
    std::queue<std::function<anet_accel_status()>> m_queue;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::atomic<bool> m_kill_threads;
    
};

} /* namespace anet_accel_rt*/

#endif // _THREAD_POOL_HPP_