use std::{env, fs, path::Path, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    winresource::WindowsResource::new().set_icon("assets/icon.ico").compile().expect("embed icon");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        // meshopt asks for "-lstdc++", which would pick the DLL version that Windows doesn't ship.
        // A search directory holding only the static archives makes the linker use those.
        let out = env::var("OUT_DIR").unwrap();
        for lib in ["libstdc++.a", "libwinpthread.a"] {
            let o = Command::new("x86_64-w64-mingw32-g++").arg(format!("-print-file-name={lib}")).output().expect("mingw g++");
            let path = String::from_utf8(o.stdout).unwrap();
            fs::copy(path.trim(), Path::new(&out).join(lib)).expect("copy static runtime");
        }
        println!("cargo:rustc-link-search=native={out}");
    }
}
