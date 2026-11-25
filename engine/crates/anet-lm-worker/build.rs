//! With the `runtime` feature, compiles the C++ bridge against the engine/lm runtime and links it
//! with OpenVINO (specs/0100 ILM-8). `ANET_LM_RUNTIME` names a folder holding the runtime's headers
//! (`include/anet_lm/`) and libraries (`lib/`); `ANET_LM_OPENVINO` the OpenVINO 2026.4.1 archive.
//!
//! With the `amd-npu` feature, links the AMD NPU worker's bridge, which the runtime's own build
//! compiles into `libanet_npu_lm_bridge.so` with every library it needs (specs/0107 NAB-7).
//! `ANET_NPU_LM_RUNTIME` names the folder holding it and the engine libraries.

fn main() {
    #[cfg(all(feature = "runtime", feature = "amd-npu"))]
    panic!(
        "the features runtime and amd-npu each build one worker against one runtime; build them apart"
    );
    #[cfg(feature = "runtime")]
    runtime::build();
    #[cfg(feature = "amd-npu")]
    amd_npu::build();
}

#[cfg(any(feature = "runtime", feature = "amd-npu"))]
fn folder(variable: &str, what: &str) -> std::path::PathBuf {
    println!("cargo:rerun-if-env-changed={variable}");
    std::path::PathBuf::from(
        std::env::var_os(variable).unwrap_or_else(|| panic!("set {variable} to {what}")),
    )
}

#[cfg(feature = "amd-npu")]
mod amd_npu {
    pub fn build() {
        let runtime = super::folder(
            "ANET_NPU_LM_RUNTIME",
            "the folder holding libanet_npu_lm_bridge.so and the engine libraries",
        );
        let bridge = runtime.join("libanet_npu_lm_bridge.so");
        assert!(
            bridge.is_file(),
            "{} holds no libanet_npu_lm_bridge.so",
            runtime.display()
        );
        println!("cargo:rerun-if-changed={}", bridge.display());
        println!("cargo:rustc-link-search=native={}", runtime.display());
        println!("cargo:rustc-link-lib=dylib=anet_npu_lm_bridge");
        // The worker finds the bridge, and through it the engine libraries, beside itself.
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags");
    }
}

#[cfg(feature = "runtime")]
mod runtime {
    pub fn build() {
        println!("cargo:rerun-if-changed=bridge/bridge.cc");
        println!("cargo:rerun-if-changed=bridge/bridge.h");
        let runtime = super::folder("ANET_LM_RUNTIME", "the built runtime (include/ and lib/)");
        let openvino = super::folder("ANET_LM_OPENVINO", "the unpacked OpenVINO 2026.4.1 archive");
        let include = runtime.join("include");
        assert!(
            include.join("anet_lm/llm_pipeline.hpp").is_file(),
            "{} holds no anet_lm/llm_pipeline.hpp",
            include.display()
        );
        let openvino_include = openvino.join("runtime/include");
        assert!(
            openvino_include.join("openvino/openvino.hpp").is_file(),
            "{} holds no openvino/openvino.hpp",
            openvino_include.display()
        );
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .file("bridge/bridge.cc")
            .include("bridge")
            // The runtime's and OpenVINO's headers as system headers: their warnings are theirs.
            .flag("-isystem")
            .flag(include.to_str().expect("the runtime path is UTF-8"))
            .flag("-isystem")
            .flag(
                openvino_include
                    .to_str()
                    .expect("the OpenVINO path is UTF-8"),
            )
            .warnings(true)
            .compile("anet_lm_worker_bridge");
        println!(
            "cargo:rustc-link-search=native={}",
            runtime.join("lib").display()
        );
        let architecture = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
            Ok("x86_64") => "intel64",
            Ok("aarch64") => "aarch64",
            other => panic!("the OpenVINO archive holds no libraries for {other:?}"),
        };
        println!(
            "cargo:rustc-link-search=native={}",
            openvino.join("runtime/lib").join(architecture).display()
        );
        // The runtime and OpenVINO name TBB without a path; the linker finds it here, and the
        // worker beside itself at run time.
        println!(
            "cargo:rustc-link-arg-bins=-Wl,-rpath-link,{}",
            openvino.join("runtime/3rdparty/tbb/lib").display()
        );
        println!("cargo:rustc-link-lib=dylib=anet_lm");
        println!("cargo:rustc-link-lib=dylib=openvino");
        // The worker finds the runtime, OpenVINO and its device plugins next to itself, wherever
        // the release puts them. OpenVINO's library names TBB without a search path of its own,
        // and a RUNPATH reaches only the worker's own libraries, so the path is written as an
        // RPATH, which the libraries the worker loads inherit.
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags");
    }
}
