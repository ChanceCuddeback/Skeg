fn main() {
    let here = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    println!("cargo:rustc-link-arg=-T{here}/chip.ld");
    println!("cargo:rerun-if-changed=chip.ld");
}
