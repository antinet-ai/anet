#include "anet-impl.h"

#include <cstdlib>
#include <exception>

static std::terminate_handler previous_terminate_handler;

ANET_NORETURN static void anet_uncaught_exception() {
    anet_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool anet_uncaught_exception_init = []{
    const char * ANET_NO_BACKTRACE = getenv("ANET_NO_BACKTRACE");
    if (ANET_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    ANET_ASSERT(prev != anet_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(anet_uncaught_exception);
    return true;
}();
