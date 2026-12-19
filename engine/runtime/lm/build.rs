fn main() {
    if let Ok(dir) = std::env::var("DEP_LM_BACKENDS_DIR") {
        println!("cargo:rustc-env=ANET_BACKENDS_DIR={}", dir);
    }
}
