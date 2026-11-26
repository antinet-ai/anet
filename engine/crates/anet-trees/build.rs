//! Builds the runtime part of `engine/trees` (specs/0081 TRE-2): the model, the bounded reader,
//! the model check, the predictor and the engine's C functions. The model importers, the model
//! builder and the configuration parser are build-machine code and stay out, so the build needs
//! no header outside the repository and no network.

use std::fs;
use std::path::{Path, PathBuf};

const RUNTIME_SOURCES: &[&str] = &[
    "src/engine_api.cc",
    "src/enum/operator.cc",
    "src/enum/task_type.cc",
    "src/enum/tree_node_type.cc",
    "src/enum/typeinfo.cc",
    "src/logging.cc",
    "src/micro_tree_file.cc",
    "src/model_check.cc",
    "src/predictor/output_shape.cc",
    "src/predictor/postprocessor.cc",
    "src/predictor/predict.cc",
    "src/serializer.cc",
];

fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let library = manifest_dir.join("../../trees");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let generated_include = out_dir.join("include");
    let version = library_version(&library.join("CMakeLists.txt"));
    write_version_header(
        &library.join("cmake/version.h.in"),
        &generated_include,
        &version,
    );
    println!(
        "cargo:rustc-env=ANET_TREES_LIBRARY_VERSION={}.{}.{}",
        version.0, version.1, version.2
    );

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(library.join("include"))
        .include(&generated_include)
        .warnings(false);
    // cargo-fuzz instruments only the Rust code; the library's C++ is where a bad model file
    // would do harm, so a fuzzing build instruments it for coverage and AddressSanitizer too.
    // It needs a clang with the libFuzzer instrumentation (CXX=<llvm>/bin/clang++).
    if std::env::var_os("CARGO_CFG_FUZZING").is_some() {
        build
            .flag("-fsanitize=fuzzer-no-link")
            .flag("-fsanitize=address")
            .flag("-fno-omit-frame-pointer");
    }
    for source in RUNTIME_SOURCES {
        let path = library.join(source);
        println!("cargo:rerun-if-changed={}", path.display());
        build.file(path);
    }
    println!(
        "cargo:rerun-if-changed={}",
        library.join("include").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        library.join("CMakeLists.txt").display()
    );
    build.compile("anet_trees");
}

fn library_version(cmake_lists: &Path) -> (String, String, String) {
    let text = fs::read_to_string(cmake_lists).expect("engine/trees/CMakeLists.txt is readable");
    let declaration = text
        .lines()
        .find(|line| line.trim_start().starts_with("project(anet_trees"))
        .expect("engine/trees/CMakeLists.txt declares project(anet_trees ...)");
    let version = declaration
        .split("VERSION")
        .nth(1)
        .and_then(|rest| {
            rest.split(|c: char| c == ')' || c.is_whitespace())
                .find(|part| !part.is_empty())
        })
        .expect("the project declaration names a VERSION");
    let mut parts = version.split('.').map(str::to_string);
    let major = parts.next().expect("a major version");
    let minor = parts.next().expect("a minor version");
    let patch = parts.next().expect("a patch version");
    (major, minor, patch)
}

fn write_version_header(template: &Path, include_dir: &Path, version: &(String, String, String)) {
    let text = fs::read_to_string(template).expect("engine/trees/cmake/version.h.in is readable");
    let header = text
        .replace("@anet_trees_VERSION_MAJOR@", &version.0)
        .replace("@anet_trees_VERSION_MINOR@", &version.1)
        .replace("@anet_trees_VERSION_PATCH@", &version.2);
    let directory = include_dir.join("anet_trees");
    fs::create_dir_all(&directory).expect("OUT_DIR is writable");
    fs::write(directory.join("version.h"), header).expect("OUT_DIR is writable");
    println!("cargo:rerun-if-changed={}", template.display());
}
