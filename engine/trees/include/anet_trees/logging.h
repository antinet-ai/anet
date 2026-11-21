/*!
 * Copyright (c) 2017-2023 by Contributors
 * \file logging.h
 * \brief logging facility for AnetTrees
 */
#ifndef ANET_TREES_LOGGING_H_
#define ANET_TREES_LOGGING_H_

#include <cstdio>
#include <ctime>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include <anet_trees/error.h>
#include <anet_trees/thread_local.h>

namespace anet_trees {

template <typename X, typename Y>
std::unique_ptr<std::string> LogCheckFormat(X const& x, Y const& y) {
  std::ostringstream os;
  os << " (" << x << " vs. " << y << ") ";
  /* CHECK_XX(x, y) requires x and y can be serialized to string. Use CHECK(x OP y) otherwise. */
  return std::make_unique<std::string>(os.str());
}

#if defined(__GNUC__) || defined(__clang__)
#define ANET_TREES_ALWAYS_INLINE inline __attribute__((__always_inline__))
#elif defined(_MSC_VER)
#define ANET_TREES_ALWAYS_INLINE __forceinline
#else
#define ANET_TREES_ALWAYS_INLINE inline
#endif

#define DEFINE_CHECK_FUNC(name, op)                                                            \
  template <typename X, typename Y>                                                            \
  ANET_TREES_ALWAYS_INLINE std::unique_ptr<std::string> LogCheck##name(const X& x, const Y& y) { \
    if (x op y)                                                                                \
      return nullptr;                                                                          \
    return LogCheckFormat(x, y);                                                               \
  }                                                                                            \
  ANET_TREES_ALWAYS_INLINE std::unique_ptr<std::string> LogCheck##name(int x, int y) {           \
    return LogCheck##name<int, int>(x, y);                                                     \
  }

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif  // __GNUC__

DEFINE_CHECK_FUNC(_LT, <)
DEFINE_CHECK_FUNC(_GT, >)
DEFINE_CHECK_FUNC(_LE, <=)
DEFINE_CHECK_FUNC(_GE, >=)
DEFINE_CHECK_FUNC(_EQ, ==)
DEFINE_CHECK_FUNC(_NE, !=)

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif  // __GNUC__

#define ANET_TREES_CHECK_BINARY_OP(name, op, x, y)                    \
  if (auto __anet_trees__log__err = ::anet_trees::LogCheck##name(x, y)) \
  ::anet_trees::LogMessageFatal(__FILE__, __LINE__).stream()          \
      << "Check failed: " << #x " " #op " " #y << *__anet_trees__log__err << ": "
#define ANET_TREES_CHECK(x) \
  if (!(x))               \
  ::anet_trees::LogMessageFatal(__FILE__, __LINE__).stream() << "Check failed: " #x << ": "
#define ANET_TREES_CHECK_LT(x, y) ANET_TREES_CHECK_BINARY_OP(_LT, <, x, y)
#define ANET_TREES_CHECK_GT(x, y) ANET_TREES_CHECK_BINARY_OP(_GT, >, x, y)
#define ANET_TREES_CHECK_LE(x, y) ANET_TREES_CHECK_BINARY_OP(_LE, <=, x, y)
#define ANET_TREES_CHECK_GE(x, y) ANET_TREES_CHECK_BINARY_OP(_GE, >=, x, y)
#define ANET_TREES_CHECK_EQ(x, y) ANET_TREES_CHECK_BINARY_OP(_EQ, ==, x, y)
#define ANET_TREES_CHECK_NE(x, y) ANET_TREES_CHECK_BINARY_OP(_NE, !=, x, y)

#define ANET_TREES_LOG_INFO ::anet_trees::LogMessage(__FILE__, __LINE__)
#define ANET_TREES_LOG_ERROR ANET_TREES_LOG_INFO
#define ANET_TREES_LOG_WARNING ::anet_trees::LogMessageWarning(__FILE__, __LINE__)
#define ANET_TREES_LOG_FATAL ::anet_trees::LogMessageFatal(__FILE__, __LINE__)
#define ANET_TREES_LOG(severity) ANET_TREES_LOG_##severity.stream()

class DateLogger {
 public:
  DateLogger() {
#if defined(_MSC_VER)
    _tzset();
#endif  // defined(_MSC_VER)
  }
  char const* HumanDate() {
#if defined(_MSC_VER)
    _strtime_s(buffer_, sizeof(buffer_));
#else  // defined(_MSC_VER)
    time_t time_value = std::time(nullptr);
    struct tm* pnow;
#if !defined(_WIN32)
    struct tm now;
    pnow = localtime_r(&time_value, &now);
#else  // !defined(_WIN32)
    pnow = std::localtime(&time_value);  // NOLINT(*)
#endif  // !defined(_WIN32)
    std::snprintf(
        buffer_, sizeof(buffer_), "%02d:%02d:%02d", pnow->tm_hour, pnow->tm_min, pnow->tm_sec);
#endif  // defined(_MSC_VER)
    return buffer_;
  }

 private:
  char buffer_[9];
};

class LogMessageFatal {
 public:
  LogMessageFatal(char const* file, int line) {
    log_stream_ << "[" << pretty_date_.HumanDate() << "] " << file << ":" << line << ": ";
  }
  LogMessageFatal(LogMessageFatal const&) = delete;
  void operator=(LogMessageFatal const&) = delete;

  std::ostringstream& stream() {
    return log_stream_;
  }
  ~LogMessageFatal() noexcept(false) {
    throw Error(log_stream_.str());
  }

 private:
  std::ostringstream log_stream_;
  DateLogger pretty_date_;
};

class LogMessage {
 public:
  LogMessage(char const* file, int line) {
    log_stream_ << "[" << DateLogger().HumanDate() << "] " << file << ":" << line << ": ";
  }
  ~LogMessage() {
    Log(log_stream_.str());
  }
  std::ostream& stream() {
    return log_stream_;
  }
  static void Log(std::string const& msg);

 private:
  std::ostringstream log_stream_;
};

class LogMessageWarning {
 public:
  LogMessageWarning(char const* file, int line) {
    log_stream_ << "[" << DateLogger().HumanDate() << "] " << file << ":" << line << ": ";
  }
  ~LogMessageWarning() {
    Log(log_stream_.str());
  }
  std::ostream& stream() {
    return log_stream_;
  }
  static void Log(std::string const& msg);

 private:
  std::ostringstream log_stream_;
};

class LogCallbackRegistry {
 public:
  using Callback = void (*)(char const*);
  LogCallbackRegistry()
      : log_callback_info_([](char const* msg) { std::cerr << msg << std::endl; }),
        log_callback_warn_([](char const* msg) { std::cerr << msg << std::endl; }) {}
  inline void RegisterCallBackLogInfo(Callback log_callback) {
    this->log_callback_info_ = log_callback;
  }
  inline Callback GetCallbackLogInfo() const {
    return log_callback_info_;
  }
  inline void RegisterCallBackLogWarning(Callback log_callback) {
    this->log_callback_warn_ = log_callback;
  }
  inline Callback GetCallbackLogWarning() const {
    return log_callback_warn_;
  }

 private:
  Callback log_callback_info_;
  Callback log_callback_warn_;
};

using LogCallbackRegistryStore = ThreadLocalStore<LogCallbackRegistry>;

}  // namespace anet_trees

#endif  // ANET_TREES_LOGGING_H_
