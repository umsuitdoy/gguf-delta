fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Cargo features are additive. In a unified graph, prefer the bundled
    // library and never link a second copy into the final binary.
    if cfg!(all(feature = "system-zstd", not(feature = "bundled-zstd"))) {
        println!("cargo:rustc-link-lib=zstd");
    }
}
