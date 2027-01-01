//! Compiles the writer of small models against the runtime's source, which
//! the runtime's own crate has already built.

use std::path::PathBuf;

const WRITER: &str = "native/small_models.cpp";

fn main() {
    let manifest = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo names the crate's folder"),
    );
    let runtime = manifest.join("../../runtime/lm-sys");
    let native = runtime.join("native");
    let settings = native.join("tests/test-lm-archs.cpp");
    println!("cargo:rerun-if-changed={WRITER}");
    println!("cargo:rerun-if-changed=native/small_models.h");
    println!("cargo:rerun-if-changed={}", settings.display());
    // The writer shares the layout of the runtime's own structures, so an
    // object made before they changed would read them wrongly.
    for headers in ["src", "common", "include", "anet/include"] {
        println!("cargo:rerun-if-changed={}", native.join(headers).display());
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file(WRITER)
        .include(&runtime)
        .include(&native)
        .include(native.join("common"))
        .include(native.join("include"))
        .include(native.join("anet/include"))
        .include(native.join("deps"))
        .flag_if_supported("-std=c++17")
        // The runtime's test is compiled for its settings alone, so most of
        // what it defines goes unused.
        .flag_if_supported("-Wno-unused-function")
        .pic(true);
    let target = std::env::var("TARGET").expect("cargo names the target");
    if target.contains("msvc") {
        build.flag("/std:c++17").flag("/EHs");
    }
    build.compile("anet_families_small_models");
}
