//! With the `runtime` feature, compiles the C++ bridge against one line of the card runtime and
//! links the runtime library (specs/0088 NPC-2). `ANET_NPU_CARD_RUNTIME` names a folder holding
//! `include/anet_accel/` and `lib/libanet_accel_rt.so`; `ANET_NPU_CARD_LINE` is 4 or 5.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(card_language_models)");
    #[cfg(feature = "runtime")]
    runtime::build();
}

#[cfg(feature = "runtime")]
mod runtime {
    use std::path::PathBuf;

    pub fn build() {
        println!("cargo:rerun-if-env-changed=ANET_NPU_CARD_RUNTIME");
        println!("cargo:rerun-if-env-changed=ANET_NPU_CARD_LINE");
        println!("cargo:rerun-if-changed=bridge/bridge.cc");
        println!("cargo:rerun-if-changed=bridge/bridge.h");
        println!("cargo:rerun-if-changed=bridge/helpers.hpp");
        println!("cargo:rerun-if-changed=bridge/language.cc");
        println!("cargo:rerun-if-changed=bridge/language_helpers.hpp");
        println!("cargo:rerun-if-changed=bridge/vision.cc");
        println!("cargo:rerun-if-changed=bridge/speech.cc");
        let runtime = PathBuf::from(
            std::env::var_os("ANET_NPU_CARD_RUNTIME")
                .expect("set ANET_NPU_CARD_RUNTIME to the built card runtime (include/ and lib/)"),
        );
        let line = std::env::var("ANET_NPU_CARD_LINE")
            .expect("set ANET_NPU_CARD_LINE to the runtime line, 4 or 5");
        assert!(
            line == "4" || line == "5",
            "ANET_NPU_CARD_LINE is {line:?}; it must be 4 or 5"
        );
        let include = runtime.join("include");
        let library = runtime.join("lib");
        assert!(
            include.join("anet_accel/anet_accel_rt.h").is_file(),
            "{} holds no anet_accel/anet_accel_rt.h",
            include.display()
        );
        let mut build = cc::Build::new();
        build.cpp(true).std("c++17").file("bridge/bridge.cc");
        // Language models run on the cards of runtime line 5 only (specs/0092).
        if line == "5" {
            build
                .file("bridge/language.cc")
                .file("bridge/vision.cc")
                .file("bridge/speech.cc")
                .flag("-isystem")
                .flag(
                    include
                        .join("card_chat")
                        .to_str()
                        .expect("the runtime path is UTF-8"),
                );
            println!("cargo:rustc-cfg=card_language_models");
            // The card chat library of specs/0093, built beside the runtime by build-npu-card-worker.
            println!("cargo:rustc-link-lib=static=anet-card-chat");
        }
        build
            .include("bridge")
            // The runtime's headers as system headers: their own deprecation warnings are the
            // runtime's, not the bridge's, and would hide the bridge's.
            .flag("-isystem")
            .flag(include.to_str().expect("the runtime path is UTF-8"))
            .define("ANET_NPU_CARD_LINE", line.as_str())
            .warnings(true)
            .compile("anet_npu_card_bridge");
        println!("cargo:rustc-env=ANET_NPU_CARD_LINE={line}");
        println!("cargo:rustc-link-search=native={}", library.display());
        println!("cargo:rustc-link-lib=dylib=anet_accel_rt");
        // The worker finds the runtime library next to itself, wherever the release puts both.
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    }
}
