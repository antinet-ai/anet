fn main() {
    // rustc gives a cdylib no SONAME, and ldconfig keys its cache on it, so
    // the library installed under /usr/local/lib names itself (specs/0061,
    // SBC-1).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libanet_client.so");
    }
}
