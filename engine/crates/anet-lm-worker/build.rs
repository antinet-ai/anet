//! With the `runtime` feature, compiles the C++ bridge against the engine/lm runtime and links it
//! with OpenVINO (specs/0100 ILM-8). `ANET_LM_RUNTIME` names a folder holding the runtime's headers
//! (`include/anet_lm/`) and libraries (`lib/`); `ANET_LM_OPENVINO` the OpenVINO 2026.4.1 archive.

fn main() {
    #[cfg(feature = "runtime")]
    runtime::build();
}

#[cfg(feature = "runtime")]
mod runtime {
    use std::path::PathBuf;

    fn folder(variable: &str, what: &str) -> PathBuf {
        println!("cargo:rerun-if-env-changed={variable}");
        PathBuf::from(
            std::env::var_os(variable).unwrap_or_else(|| panic!("set {variable} to {what}")),
        )
    }

    pub fn build() {
        println!("cargo:rerun-if-changed=bridge/bridge.cc");
        println!("cargo:rerun-if-changed=bridge/bridge.h");
        let runtime = folder("ANET_LM_RUNTIME", "the built runtime (include/ and lib/)");
        let openvino = folder("ANET_LM_OPENVINO", "the unpacked OpenVINO 2026.4.1 archive");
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
