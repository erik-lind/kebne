// Embed nets/default.bin in the engine if it exists (cfg embedded_net); otherwise the
// engine starts with the hand-written evaluation and a net can be given with EvalFile.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(embedded_net)");
    println!("cargo:rerun-if-changed=nets/default.bin");
    println!("cargo:rerun-if-changed=build.rs");
    if std::path::Path::new("nets/default.bin").exists() {
        println!("cargo:rustc-cfg=embedded_net");
    }
}
