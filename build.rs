use std::env;
use std::path::{Path, PathBuf};

fn main() {
    // 1. Native multithreaded xatlas (MIT)
    println!("cargo:rerun-if-changed=vendor/xatlas/xatlas.h");
    println!("cargo:rerun-if-changed=vendor/xatlas/xatlas.cpp");
    println!("cargo:rerun-if-changed=vendor/xatlas/xatlas_shim.cpp");

    let mut xatlas = cc::Build::new();
    xatlas
        .cpp(true)
        .file("vendor/xatlas/xatlas.cpp")
        .file("vendor/xatlas/xatlas_shim.cpp")
        .include("vendor/xatlas")
        .define("XA_MULTITHREADED", "1")
        .opt_level(3)
        .warnings(false);
    if cfg!(target_env = "msvc") {
        xatlas.flag("/std:c++17").flag("/EHsc");
    } else {
        xatlas.flag("-std=c++17");
    }
    xatlas.compile("qf_xatlas");

    // 2. Native Blender QuadriFlow (GPL-2.0-or-later / MIT) + Eigen 3.4 + LEMON 1.3.1
    println!("cargo:rerun-if-changed=vendor/quadriflow/quadriflow_shim.cpp");
    println!("cargo:rerun-if-changed=vendor/quadriflow/3rd/lemon-1.3.1/lemon/config.h");

    let mut qf = cc::Build::new();
    qf.cpp(true)
        .file("vendor/quadriflow/quadriflow_shim.cpp")
        .file("vendor/quadriflow/src/adjacent-matrix.cpp")
        .file("vendor/quadriflow/src/dedge.cpp")
        .file("vendor/quadriflow/src/hierarchy.cpp")
        .file("vendor/quadriflow/src/loader.cpp")
        .file("vendor/quadriflow/src/localsat.cpp")
        .file("vendor/quadriflow/src/merge-vertex.cpp")
        .file("vendor/quadriflow/src/optimizer.cpp")
        .file("vendor/quadriflow/src/parametrizer.cpp")
        .file("vendor/quadriflow/src/parametrizer-flip.cpp")
        .file("vendor/quadriflow/src/parametrizer-int.cpp")
        .file("vendor/quadriflow/src/parametrizer-mesh.cpp")
        .file("vendor/quadriflow/src/parametrizer-scale.cpp")
        .file("vendor/quadriflow/src/parametrizer-sing.cpp")
        .file("vendor/quadriflow/src/subdivide.cpp")
        .file("vendor/quadriflow/3rd/lemon-1.3.1/lemon/arg_parser.cc")
        .file("vendor/quadriflow/3rd/lemon-1.3.1/lemon/base.cc")
        .file("vendor/quadriflow/3rd/lemon-1.3.1/lemon/color.cc")
        .file("vendor/quadriflow/3rd/lemon-1.3.1/lemon/lp_base.cc")
        .file("vendor/quadriflow/3rd/lemon-1.3.1/lemon/lp_skeleton.cc")
        .file("vendor/quadriflow/3rd/lemon-1.3.1/lemon/random.cc")
        .include("vendor/quadriflow/src")
        .include("vendor/quadriflow/patches")
        .include("vendor/quadriflow/3rd/pcg32")
        .include("vendor/quadriflow/3rd/pss")
        .include("vendor/quadriflow/3rd/lemon-1.3.1")
        .include("vendor/eigen")
        .define("WITH_OMP", "1")
        .opt_level(3)
        .warnings(false);

    if cfg!(windows) {
        qf.file("vendor/quadriflow/3rd/lemon-1.3.1/lemon/bits/windows.cc");
        qf.define("WIN32", None);
        qf.define("_USE_MATH_DEFINES", None);
        qf.define("NOMINMAX", None);
    }

    if cfg!(target_env = "msvc") {
        qf.flag("/std:c++17").flag("/EHsc").flag("/openmp");
    } else {
        qf.flag("-std=c++17").flag("-fopenmp");
    }
    qf.compile("qf_quadriflow");

    // 3. Embedded Native CUDA Inference Bridge (TRELLIS.2, UniRig, UniMate, Flan-T5-base)
    if env::var("CARGO_FEATURE_EMBEDDED_CUDA").is_ok() {
        build_embedded_cuda();
    }
}

fn build_embedded_cuda() {
    println!("cargo:rerun-if-changed=vendor/tsr_bridge/qf_cuda_bridge.cpp");
    println!("cargo:rerun-if-env-changed=QUADFORGE_TSR_SRC");
    println!("cargo:rerun-if-env-changed=QUADFORGE_TSR_BUILD");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=OPENCV_LIB_DIR");

    let tsr_src = env::var("QUADFORGE_TSR_SRC")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.join("lib/tsr").is_dir())
        .expect("embedded-cuda requires QUADFORGE_TSR_SRC pointing to the inference runtime checkout (or build without --features embedded-cuda for standalone retopo/UV/PBR)");

    let tsr_build = env::var("QUADFORGE_TSR_BUILD")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.join("lib/tsr/tsr_core.lib").exists() || p.join("lib/tsr/libtsr_core.a").exists())
        .or_else(|| {
            let b = tsr_src.join("build");
            (b.join("lib/tsr/tsr_core.lib").exists() || b.join("lib/tsr/libtsr_core.a").exists())
                .then_some(b)
        })
        .expect("embedded-cuda requires QUADFORGE_TSR_BUILD pointing to built static inference libraries");

    let cuda_root = env::var("CUDA_PATH")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.exists())
        .or_else(|| {
            [
                PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"),
                PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"),
                PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"),
                PathBuf::from("/usr/local/cuda"),
            ]
            .into_iter()
            .find(|p| p.exists())
        })
        .expect("CUDA Toolkit not found (set CUDA_PATH)");

    let mut bridge = cc::Build::new();
    bridge
        .cpp(true)
        .file("vendor/tsr_bridge/qf_cuda_bridge.cpp")
        .include(tsr_src.join("lib/tsr"))
        .include(tsr_src.join("src"))
        .include(tsr_src.join("third_party"))
        .include(cuda_root.join("include"))
        .define("CUDA_API_PER_THREAD_DEFAULT_STREAM", None)
        .opt_level(3)
        .warnings(false);

    if cfg!(target_env = "msvc") {
        bridge.flag("/std:c++20").flag("/EHsc").flag("/utf-8").flag("/permissive-");
    } else {
        bridge.flag("-std=c++20");
    }
    bridge.compile("qf_cuda_bridge");

    // Link paths
    let lib_tsr = tsr_build.join("lib/tsr");
    let lib_mesh = lib_tsr.join("ops/mesh");
    let lib_src = tsr_build.join("src");
    let cuda_lib = cuda_root.join(if cfg!(windows) { "lib/x64" } else { "lib64" });

    println!("cargo:rustc-link-search=native={}", lib_src.display());
    println!("cargo:rustc-link-search=native={}", lib_tsr.display());
    println!("cargo:rustc-link-search=native={}", lib_mesh.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());

    // Link ONLY the 3D asset inference slice of tessera!
    let static_libs = [
        "tsr_serve_io",
        "tsr_model_trellis2",
        "tsr_model_unirig",
        "tsr_model_unirig_skin",
        "tsr_model_unimate",
        "tsr_models_common",
        "tsr_clipper164",
        "tsr_graph",
        "tsr_ops",
        "tsr_surface_xatlas",
        "tsr_surface_telea",
        "tsr_surface_cumesh",
        "tsr_surface_remesh",
        "tsr_surface_cubvh",
        "tsr_surface_nvdiffrast",
        "tsr_surface_eager",
        "tsr_core",
    ];
    for lib in static_libs {
        println!("cargo:rustc-link-lib=static={lib}");
    }

    // GEMM provider: self-contained static CUDA GEMM library (qf_gemm.cu) replaces
    // cublas64_13.dll & cublasLt64_13.dll completely -> ZERO external BLAS DLLs!
    compile_qf_gemm(&cuda_root);

    // Static CUDA runtime only (zero cublas/cublasLt/cufft/opencv DLLs!)
    for lib in ["cudart_static", "cudadevrt"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    let _ = Path::new(".");
}

fn compile_qf_gemm(cuda_root: &Path) {
    println!("cargo:rerun-if-changed=vendor/blas_shim/qf_gemm.cu");
    println!("cargo:rerun-if-env-changed=QUADFORGE_CUDA_ARCH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join("qf_gemm.obj");
    let lib_path = out_dir.join("qf_gemm.lib");
    let nvcc = cuda_root.join("bin").join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
    let arch = env::var("QUADFORGE_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());

    let mut cmd = std::process::Command::new(&nvcc);
    cmd.arg("-c")
        .arg("vendor/blas_shim/qf_gemm.cu")
        .arg("-o")
        .arg(&obj_path)
        .arg("-O3")
        .arg(format!("-arch={arch}"))
        .arg("--default-stream=per-thread")
        .arg("-I")
        .arg(cuda_root.join("include"));
    if cfg!(target_env = "msvc") {
        cmd.arg("-Xcompiler=/MD,/O2,/EHsc,/wd4819");
    } else {
        cmd.arg("-Xcompiler=-O3,-fPIC");
    }
    let status = cmd.status().expect("failed to invoke nvcc for qf_gemm.cu");
    assert!(status.success(), "nvcc failed compiling vendor/blas_shim/qf_gemm.cu");

    if cfg!(target_env = "msvc") {
        let tool = cc::windows_registry::find_tool(&env::var("TARGET").unwrap(), "lib.exe")
            .expect("failed to locate MSVC lib.exe");
        let mut ar = tool.to_command();
        ar.arg("/NOLOGO")
            .arg(format!("/OUT:{}", lib_path.display()))
            .arg(&obj_path);
        let ar_st = ar.status().expect("failed to invoke lib.exe");
        assert!(ar_st.success(), "lib.exe failed creating qf_gemm.lib");
    } else {
        let lib_a = out_dir.join("libqf_gemm.a");
        let ar_st = std::process::Command::new("ar")
            .args(["crs"])
            .arg(&lib_a)
            .arg(&obj_path)
            .status()
            .expect("failed to invoke ar");
        assert!(ar_st.success(), "ar failed creating libqf_gemm.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=qf_gemm");
}
