# AnetVision C++ Coding Standard

> This standard is based on the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html), simplified and adapted to this project.
> It applies to the C++17 standard.

---

## 1. Files and Directories

### 1.1 File Naming

- Header files use the `.h` suffix; source files use the `.cc` suffix
- Use **PascalCase**: `VideoDecoder.h`, `StreamViewer.cc`
- A file name should match the name of its main class

### 1.2 Header Guards

- Always use `#pragma once`

### 1.3 Include Order

Order includes as follows, with a blank line between groups:

```cpp
// 1. The corresponding header
#include "media/VideoDecoder.h"

// 2. C/C++ standard library
#include <chrono>
#include <memory>
#include <string>

// 3. Third-party libraries
#include "bmcv_api_ext.h"

// 4. Other modules in this project
#include "mem/DeviceContext.h"
#include "util/MVLogFormat.h"
```

### 1.4 Do Not Use `using namespace` in Headers

```cpp
// ❌ Bad — pollutes every translation unit that includes this header
using namespace MVAD;

// ✅ Good — use it in a .cc file, or use fully qualified names
```

### 1.5 Separate Declaration from Implementation

Headers (`.h`) contain only declarations; implementations go in the corresponding source file (`.cc`):

```cpp
// ❌ Bad — implementation inlined in the header
class DurationStat {
public:
    void BeginSample() {
        auto idx = index_.load(std::memory_order_relaxed);
        samples_[idx].start_time = Clock::now();
    }
};

// ✅ Good — the header only declares
class DurationStat {
public:
    void BeginSample();
};

// ✅ Good — the implementation lives in the .cc file
void DurationStat::BeginSample() {
    auto idx = index_.load(std::memory_order_relaxed);
    samples_[idx].start_time = Clock::now();
}
```

**Exceptions**: template classes and functions, `= default`/`= delete` declarations, and trivial one-line getters may stay in the header.

---

## 2. Naming Rules

### 2.1 Overview

| Kind | Style | Example |
| ------ | ------ | ------ |
| Namespace | `snake_case` | `anet::vision::media` |
| Class/struct | `PascalCase` | `VideoDecoder`, `DurationStat` |
| Function/method | `PascalCase` | `SendPacket()`, `GetFrame()` |
| Class member variable | `snake_case_` (trailing underscore) | `frame_index_`, `codec_type_` |
| Struct member | `snake_case` (no suffix) | `frame_index`, `codec_type` |
| Local variable | `snake_case` | `frame_count`, `ret` |
| Constant/constexpr | `k` + `PascalCase` | `kMaxCacheSize`, `kDefaultFps` |
| Enumerator | `k` + `PascalCase` | `kStreamEnd`, `kEmptyFrame` |
| Macro (avoid where possible) | `UPPER_SNAKE_CASE` | `MLOG_INFO` |
| Template parameter | `PascalCase` | `DataType`, `QueueType` |

### 2.2 Member Variables

Members are named according to whether the owning type is a `class` or a `struct`:

- **Class (`class`)**: used for objects that encapsulate internal state. Member variables always take a trailing underscore `_` and never the `m_` prefix (Hungarian notation):

```cpp
// ❌ Bad
bool m_isRunning;
std::string m_name;
int mIndex;

// ✅ Good
bool is_running_;
std::string name_;
int index_;
```

- **Struct (`struct`)**: used only for passive data (all members `public`). Member variables use plain `snake_case` **without a trailing underscore**:

```cpp
// ✅ Good
struct Point {
    int x_coordinate;
    int y_coordinate;
};
```

### 2.3 Boolean Variables and Methods

Boolean variables use prefixes such as `is_`/`has_`/`should_`; the matching query methods follow the same pattern:

```cpp
bool is_opened_;
bool has_key_frame_;

bool IsOpened() const;
bool HasKeyFrame() const;
```

---

## 3. Namespaces

### 3.1 Use `anet_vision` as the Top-Level Namespace

All new code must live under `anet::vision::`, with a sub-namespace per module:

| Module | Namespace |
| ------ | ---------- |
| Media | `anet::vision::media` |
| Flow | `anet::vision::flow` |
| Inference | `anet::vision::infer` |
| Utilities | `anet::vision::util` |
| Linkage | `anet::vision::linkage` |
| Memory | `anet::vision::mem` |
| Network | `anet::vision::network` |
| Application | `anet::vision::app` |
| Database | `anet::vision::db` |
| Platform | `anet::vision::platform` |

> The legacy `MVAD`, `MVC` and `MVAL` namespaces have been removed entirely; new code must not use them.

### 3.2 Put Type Aliases Inside a Namespace

```cpp
// ❌ Bad — using in the global namespace
using VideoFramePtr = std::shared_ptr<anet::vision::media::VideoFrame>;

// ✅ Good — inside the namespace
namespace anet::vision::media {
using VideoFramePtr = std::shared_ptr<VideoFrame>;
}
```

---

## 4. Class Design

### 4.1 Construction and Destruction

- Declare special member functions explicitly with `= default` / `= delete`
- Declare non-copyable classes explicitly with `= delete`
- Do not call virtual functions from a destructor

### 4.2 Virtual Functions

- Base class destructors must be declared `virtual`
- Overrides in derived classes use the `override` keyword and do not repeat `virtual`

```cpp
// ❌ Bad
virtual bool Open() override;

// ✅ Good
bool Open() override;
```

### 4.3 Member Declaration Order

```cpp
public → protected → private
```

Within each access block, order members as follows:

1. Type aliases / nested types
2. Constructors / destructor
3. Methods
4. Data members

---

## 5. Functions

### 5.1 Parameter Passing

| Case | Approach | Example |
| ------ | ------ | ------ |
| Read-only small type (int, bool, ptr) | By value | `int count` |
| Read-only large type | `const&` | `const std::string& name` |
| Takes ownership | By value + `std::move` | `std::string name` → `name_ = std::move(name)` |
| Output parameter (avoid where possible) | Pointer | `bool Get(Result* out)` |
| Uses the object only (no ownership) | `const T&` or `T*` | `const VideoFrame& frame` |
| Shared ownership | By value + `std::move` | `VideoFramePtr frame` → `frame_ = std::move(frame)` |
| Transfers ownership | `unique_ptr<T>` | `std::unique_ptr<Decoder> decoder` |

```cpp
// ❌ Bad — passing a large object by value makes an unnecessary copy
VideoFramePtr DecodeJpeg(const std::vector<uint8_t> data);

// ✅ Good
VideoFramePtr DecodeJpeg(const std::vector<uint8_t>& data);
```

### 5.2 Const Correctness

- Every method that does not modify object state must be declared `const`
- Getters must be `const`

```cpp
// ❌ Bad
size_t GetWidth();
bool IsOpened();

// ✅ Good
size_t GetWidth() const;
bool IsOpened() const;
```

### 5.3 Return Values

- Do not write `return;` at the end of a `void` function
- Prefer return values over output parameters

---

## 6. Memory and Resource Management

### 6.1 No Raw new/delete or malloc/free

Prefer RAII and smart pointers:

```cpp
// ❌ Bad
BMVidFrame* frame = (BMVidFrame*)malloc(sizeof(BMVidFrame));
// ... easy to forget the free

// ✅ Good
auto frame = std::make_unique<BMVidFrame>();
```

When interacting with a C API, wrap it with a custom deleter:

```cpp
auto handle = std::unique_ptr<BMVidFrame, decltype(&free)>(
    static_cast<BMVidFrame*>(malloc(sizeof(BMVidFrame))), free);
```

### 6.2 No C-Style Casts

```cpp
// ❌ Bad
frame = (BMVidFrame*)malloc(sizeof(BMVidFrame));
aclRegCommand((char*)"setll", ...);

// ✅ Good
frame = static_cast<BMVidFrame*>(malloc(sizeof(BMVidFrame)));
// Or better: use const_cast (only when removing const is truly required)
```

---

## 7. Thread Safety

### 7.1 Use Atomics or Locks for Shared State

Flags read and written across threads must use `std::atomic`:

```cpp
// ❌ Bad — reading and writing a plain bool from multiple threads
bool stop_ = true;

// ✅ Good
std::atomic<bool> stop_{true};
```

### 7.2 Using Locks

- Prefer `std::lock_guard` / `std::scoped_lock`
- Use `std::unique_lock` only when a condition variable or a manual unlock is needed
- Hold locks as briefly as possible; do not perform IO or slow operations while holding a lock

---

## 8. Constants

### 8.1 Use constexpr Instead of #define

```cpp
// ❌ Bad
#define IMAGE_DEFAULT_SAVE_QUALITY 95
#define DURATIONSTAT_MAXSIZE (3000)
#define H264_NAL_SPS 7

// ✅ Good
constexpr int kImageDefaultSaveQuality = 95;
constexpr int kDurationStatMaxSize     = 3000;
constexpr int kH264NalSps              = 7;
```

### 8.2 Magic Numbers

Unnamed numeric constants must not appear directly in code:

```cpp
// ❌ Bad
dec_params.streamBufferSize = 0x500000;
std::this_thread::sleep_for(std::chrono::milliseconds(100));

// ✅ Good
constexpr size_t kStreamBufferSize = 0x500000;  // 5MB
constexpr auto kCloseWaitDuration  = std::chrono::milliseconds(100);
```

---

## 9. Comments

### 9.1 Language

All comments are written in **English** only.

### 9.2 File Header

Use a short file header without `@Author`/`@Date` fields (git tracks those):

```cpp
// Brief description of what this file/class does.
// More details if needed.
```

### 9.3 Comment Style

- End-of-line comments use `//`, separated from the code by two spaces
- For multi-line comments, prefer several `//` lines over `/* */`
- Do not commit commented-out code; git history keeps old code
- TODO format: `// TODO(author): description`

```cpp
// ❌ Bad — commented-out code
// if (m_isNetwork) {
//     m_fmtCtx->use_wallclock_as_timestamps = 1;
// }

// ❌ Bad — fragmentary, unclear comments
// loop play  must be vod file
// find stream...

// ✅ Good
// Skip repeated open for local file loop playback.
```

---

## 10. Error Handling

### 10.1 Log Levels

| Level | Use |
| ------- | ------ |
| `MLOG_DEBUG` | Development and debugging information; not emitted in production |
| `MLOG_INFO` | Normal lifecycle events (startup, shutdown, configuration changes) |
| `MLOG_WARN` | Recoverable abnormal conditions |
| `MLOG_ERRO` | Unrecoverable errors |

### 10.2 Return Values vs Exceptions

- Performance-sensitive hot paths use return values (`bool`, `ErrorEnum`, `std::optional`)
- Unrecoverable errors during construction may use exceptions
- Catch exceptions as `const std::exception&`

---

## 11. Modern C++ Practices

| Rule | Description |
| ------ | ------ |
| Use `auto` | Use `auto` when the type is obvious, but do not overuse it at the cost of readability |
| Use `nullptr` | Never use `NULL` or `0` for a null pointer |
| Use range-based for | `for (const auto& item : container)` |
| Use `enum class` | Never use unscoped `enum` |
| Initialization | Prefer brace initialization: `int count{0};` |
| Use `[[nodiscard]]` | Mark functions whose return value must be checked |
