"""Exercise the real reset implementation without ever executing a reboot.

A reset clears the worker's resettable data, keeps the model-protection
directory and then asks the service for one reboot through the host helper
(specs/0039, HHL-6); the worker runs no reboot command itself.

Run with Python 3 and a C++17 compiler (CXX may select the compiler).
Only the host-change request, logging and delays are stubbed; reset and filesystem logic
are compiled from src/platform/SystemReboot.cc for each supported backend.
"""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ResetBackendTest(unittest.TestCase):
    def test_reset_lifecycle(self):
        compiler = (os.environ.get("CXX") or shutil.which("c++")
                    or shutil.which("clang++") or shutil.which("cl"))
        self.assertTrue(compiler, "C++17 compiler required; set CXX")
        with tempfile.TemporaryDirectory(prefix="anet-vision-reset-") as tmp:
            root = Path(tmp)
            stubs = {
                "sys/reboot.h": "#pragma once\n",
                "unistd.h": "#pragma once\ninline void sync() {}\n",
                "util/Log.h": """#pragma once
#define LOG_INFO(...) ((void)0)
#define LOG_WARN(...) ((void)0)
#define LOG_ERRO(...) ((void)0)
namespace anet::vision::log { inline void FlushLog() {} }
""",
                "util/TimingConstants.h": """#pragma once
#include <chrono>
namespace anet::vision::timing {
constexpr auto kServiceReadyDelay = std::chrono::milliseconds(0);
constexpr auto kRebootGracePeriod = std::chrono::milliseconds(0);
}
""",
            }
            for name, content in stubs.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            harness = root / "reset_test.cc"
            harness.write_text(r'''
#include "platform/SystemReboot.h"
#include "util/HostChanges.h"
#include <filesystem>
#include <fstream>
#include <iostream>
namespace fs = std::filesystem;
int reboot_calls = 0;
namespace anet::vision::util::host {
Outcome Ask(const nlohmann::json& change) {
    if (change.at("change") != "reboot" || change.at("reason") != "backend regression") return {false, "unexpected"};
    ++reboot_calls;
    return {true, ""};
}
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const fs::path root = argv[1];
    fs::create_directories(root / "conf");
    fs::create_directories(root / "model-guard");
    std::ofstream(root / "conf" / "settings.json") << "settings";
    std::ofstream(root / "model-guard" / "certificate") << "authorization";
    {
        anet::vision::platform::RebootManager manager;
        manager.Reset("backend regression", root.string());
    } // Joins the real asynchronous reset task before checking effects.
    const bool cleared = !fs::exists(root / "conf");
    std::string authorization;
    std::ifstream(root / "model-guard" / "certificate") >> authorization;
    if (!cleared || reboot_calls != 1 || authorization != "authorization") {
        std::cerr << "cleared=" << cleared << " reboot_calls=" << reboot_calls << '\n';
        return 1;
    }
}
''', encoding="utf-8")
            for backend in ("CPU", "RKNN", "SOPHON"):
                with self.subTest(backend=backend):
                    binary = root / (backend + (".exe" if os.name == "nt" else ""))
                    command = [compiler, "-std=c++17", "-pthread",
                               f"-DANET_VISION_NN_USE_{backend}_BACKEND", "-I", str(root),
                               "-I", str(ROOT / "src"), "-I", str(ROOT / "3rd/include"),
                               str(ROOT / "src/platform/SystemReboot.cc"),
                               str(harness), "-o", str(binary)]
                    if Path(compiler).name.lower() in ("cl", "cl.exe"):
                        command = [compiler, "/nologo", "/std:c++17", "/EHsc",
                                   f"/DANET_VISION_NN_USE_{backend}_BACKEND",
                                   "/I" + str(root), "/I" + str(ROOT / "src"),
                                   "/I" + str(ROOT / "3rd/include"),
                                   str(ROOT / "src/platform/SystemReboot.cc"),
                                   str(harness), "/Fe:" + str(binary)]
                    build = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                           errors="replace")
                    self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
                    result = subprocess.run(
                        [str(binary), str(root / (backend + "-data"))],
                        capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
