#pragma once

#include <exception>
#include <future>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace anet_edge_llm
{

//! Share in-flight and completed plugin JIT compilations by semantic key.
template <typename Key, typename Result, typename Hasher>
class PluginJitCompileCache
{
public:
    template <typename CompileFunction>
    Result getOrCompile(Key const& key, CompileFunction&& compile)
    {
        std::shared_future<Result> future;
        std::promise<Result> promise;
        bool compileThisThread{false};
        {
            std::lock_guard<std::mutex> lock(mMutex);
            auto const findIter = mCache.find(key);
            if (findIter != mCache.end())
            {
                future = findIter->second;
            }
            else
            {
                compileThisThread = true;
                future = promise.get_future().share();
                mCache.emplace(key, future);
            }
        }

        if (!compileThisThread)
        {
            return future.get();
        }

        try
        {
            Result result = std::forward<CompileFunction>(compile)();
            promise.set_value(std::move(result));
        }
        catch (...)
        {
            std::exception_ptr const exception = std::current_exception();
            {
                std::lock_guard<std::mutex> lock(mMutex);
                mCache.erase(key);
            }
            promise.set_exception(exception);
            std::rethrow_exception(exception);
        }
        return future.get();
    }

private:
    std::mutex mMutex;
    std::unordered_map<Key, std::shared_future<Result>, Hasher> mCache;
};

} // namespace anet_edge_llm
