/* QuadForge Native In-Process CUDA Inference Bridge (TRELLIS.2, UniRig, UniMate, Flan-T5-base).
 * Statically links ONLY the 3D asset inference subset of tessera directly into quadforge.exe.
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/device/device.hpp"
#include "models/_families/relative_text/encoder.hpp"
#include "models/_runtime/numerics.hpp"
#include "models/_runtime/residency.hpp"
#include "models/_runtime/spec.hpp"
#include "models/_runtime/stage.hpp"
#include "models/_runtime/stage_pipeline.hpp"
#include "models/stages.hpp"
#include "models/trellis2/pipeline.hpp"
#include "models/trellis2/slat_stages.hpp"
#include "models/trellis2/stages.hpp"
#include "models/unimate/stages.hpp"
#include "models/unirig/pipeline.hpp"
#include "models/unirig/pipeline_stages.hpp"
#include "models/unirig/stages.hpp"
#include "nlohmann/json.hpp"
#include "serve/numerics.hpp"
#include "serve/protocol.hpp"
#include "serve/registry.hpp"

namespace tsr::models {

const std::vector<StageEntry>& stage_table() {
    static const std::vector<StageEntry> table = {
        // TRELLIS.2 512 (DINOv3 + Structure Flow/VAE + SLat Shape/Texture Flow + Shape/Texture VAE + Mesh Paint)
        {"trellis2", "dino_patch_embed", "dino.in.pixel_values [1,3,H,W] f32", &trellis2::stage_dino_patch_embed},
        {"trellis2", "dino_vit", "dino.in.pixel_values [1,3,512|1024,512|1024] f32", &trellis2::stage_dino_vit},
        {"trellis2_dino", "dino_patch_embed", "dino.in.pixel_values [1,3,H,W] f32", &trellis2::stage_dino_patch_embed},
        {"trellis2_dino", "dino_vit", "dino.in.pixel_values [1,3,512|1024,512|1024] f32", &trellis2::stage_dino_vit},
        {"trellis2", "structure_flow", "trellis2.structure.{x,t,cond} BF16", &trellis2::stage_structure_flow},
        {"trellis2", "structure_vae_logits", "trellis2.structure_vae.latent [1,8,16,16,16] BF16", &trellis2::stage_structure_vae_logits},
        {"trellis2", "slat_flow_step", "slat.in.{coords,x,cond,t} (texture adds shape_slat)", &trellis2::stage_slat_flow_step},
        {"trellis2", "shape_vae_decode", "shape_vae.in.{coords,latent}", &trellis2::stage_shape_vae_decode},
        {"trellis2", "texture_vae_decode", "texture_vae.in.{coords,latent,subdiv.l0..l3}", &trellis2::stage_texture_vae_decode},
        {"trellis2", "mesh_extract", "mesh.in.{shape_coords,shape_head,texture_coords,texture_head}", &trellis2::stage_mesh_extract},

        // UniRig (Skeleton + Skinning)
        {"unirig", "mesh_encoder", "mesh.in points/normals", &unirig::stage_mesh_encoder},
        {"unirig", "skeleton_decoder", "decoder.in.embeddings", &unirig::stage_skeleton_decoder},
        {"unirig", "skeleton_token_decoder", "decoder.in.{conditioning,tokens}", &unirig::stage_skeleton_token_decoder},
        {"unirig", "mesh_prepare", "mesh.in.{vertices,faces}", &unirig::stage_mesh_prepare},
        {"unirig", "skeleton_generate", "prepared model + skeleton component", &unirig::stage_skeleton_generate},
        {"unirig", "skin_predict", "prepared model + rig + skin component", &unirig::stage_skin_predict},

        // UniMate + Flan-T5-base
        {"unimate", "condition", "unimate.in skeleton fields", &unimate::stage_condition},
        {"unimate", "denoise", "unimate.in skeleton + noise", &unimate::stage_denoise},
        {"unimate", "sample", "unimate.in skeleton + noise + prompt", &unimate::stage_sample},
        {"flan_t5_base", "text", "text.in.ids I32 [1,T]", &families::relative_text::stage_text},
    };
    return table;
}

const std::vector<PipelineFactoryEntry>& pipeline_table() {
    static const std::vector<PipelineFactoryEntry> table = {
        {"trellis2_dino", &create_stage_pipeline},
        {"flan_t5_base", &create_stage_pipeline},
        {"unimate", &create_stage_pipeline},
        {"unirig", &unirig::create_pipeline},
        {"trellis2", &trellis2::create_pipeline},
    };
    return table;
}

StageFn stage_runner(const std::string& model, const std::string& stage) {
    std::string known;
    for (const StageEntry& e : stage_table()) {
        if (e.model == model && e.stage == stage) return e.run;
        known += std::string(known.empty() ? "" : ", ") + e.model + "/" + e.stage;
    }
    throw std::invalid_argument("no stage " + model + "/" + stage + " (registered: " + known + ")");
}

void tap_stage(const StageRun& run) {
    const NumericsScope numerics(run.numerics);
    const StageFn fn = stage_runner(Spec::load(run.spec_path).model(), run.stage);
    StageContext ctx(run);
    sync_device();
    fn(ctx);
    sync_device();
    for (const auto& [key, value] : numerics.diagnostics()) {
        ctx.output_metadata("tessera.numerics." + key, value);
    }
    ctx.finish();
}

}  // namespace tsr::models

namespace {

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = std::min(msg.size(), cap - 1);
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

// Suppresses verbose per-op diagnostic spam written to std::clog (e.g. 4,210 lines in structure_flow).
struct ClogSilencer {
    std::streambuf* prev;
    ClogSilencer() : prev(std::clog.rdbuf(nullptr)) {}
    ~ClogSilencer() { std::clog.rdbuf(prev); }
};

tsr::models::StageRun build_stage_run(
    const char* spec_path,
    const char* ckpt_path,
    const char* stage,
    const char* inputs_path,
    const char* out_path,
    const char* tap_includes_json,
    const char* components_json,
    const char* attention_opt
) {
    tsr::models::StageRun run;
    run.spec_path = spec_path ? spec_path : "";
    run.checkpoint_path = ckpt_path ? ckpt_path : "";
    run.stage = stage ? stage : "";
    if (inputs_path && inputs_path[0] != '\0') run.inputs_path = inputs_path;
    if (out_path && out_path[0] != '\0') run.out_path = out_path;

    if (tap_includes_json && tap_includes_json[0] != '\0') {
        auto arr = nlohmann::json::parse(tap_includes_json);
        for (const auto& s : arr) {
            run.tap_prefixes.push_back(s.get<std::string>());
        }
    }
    if (components_json && components_json[0] != '\0') {
        auto arr = nlohmann::json::parse(components_json);
        std::vector<std::string> args;
        for (const auto& c : arr) {
            args.push_back("--component");
            args.push_back(c.at("role").get<std::string>());
            args.push_back("--component-spec-id");
            args.push_back(c.at("spec_id").get<std::string>());
            args.push_back("--component-spec");
            args.push_back(c.at("spec_path").get<std::string>());
            args.push_back("--component-checkpoint");
            args.push_back(c.at("checkpoint").get<std::string>());
            if (c.contains("prefix") && !c.at("prefix").get<std::string>().empty()) {
                args.push_back("--component-prefix");
                args.push_back(c.at("prefix").get<std::string>());
            }
        }
        if (!args.empty()) {
            run.components = tsr::models::parse_stage_component_bindings(args);
        }
    }
    if (attention_opt && attention_opt[0] != '\0') {
        nlohmann::json nj = {{"attention", std::string(attention_opt)}};
        run.numerics = tsr::serve::parse_numerics(nj);
    }
    return run;
}

}  // namespace

extern "C" {

int qf_cuda_device_info(char* name_buf, size_t name_cap, size_t* total_mib, size_t* free_mib) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (name_buf && name_cap > 0) name_buf[0] = '\0';
        if (total_mib) *total_mib = 0;
        if (free_mib) *free_mib = 0;
        return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        if (name_buf && name_cap > 0) {
            size_t n = std::min(std::strlen(prop.name), name_cap - 1);
            std::memcpy(name_buf, prop.name, n);
            name_buf[n] = '\0';
        }
        if (total_mib) *total_mib = prop.totalGlobalMem / (1024ULL * 1024ULL);
    }
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
        if (free_mib) *free_mib = f / (1024ULL * 1024ULL);
        if (total_mib && t > 0) *total_mib = t / (1024ULL * 1024ULL);
    }
    return count;
}

int qf_cuda_tap(
    const char* spec_path,
    const char* ckpt_path,
    const char* stage,
    const char* inputs_path,
    const char* out_path,
    const char* tap_includes_json,
    const char* components_json,
    const char* attention_opt,
    char* err_buf,
    size_t err_cap
) {
    try {
        ClogSilencer quiet;
        auto run = build_stage_run(
            spec_path, ckpt_path, stage, inputs_path, out_path,
            tap_includes_json, components_json, attention_opt
        );
        tsr::models::tap_stage(run);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in qf_cuda_tap");
        return -2;
    }
}

void* qf_cuda_session_open(
    const char* spec_path,
    const char* ckpt_path,
    const char* stage,
    const char* tap_includes_json,
    const char* components_json,
    char* err_buf,
    size_t err_cap
) {
    try {
        auto run = build_stage_run(
            spec_path, ckpt_path, stage, nullptr, nullptr,
            tap_includes_json, components_json, nullptr
        );
        return new tsr::models::StageSession(std::move(run));
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in qf_cuda_session_open");
        return nullptr;
    }
}

int qf_cuda_session_run(
    void* handle,
    const char* inputs_path,
    const char* out_path,
    const char* attention_opt,
    char* err_buf,
    size_t err_cap
) {
    if (!handle) {
        write_err(err_buf, err_cap, "null StageSession handle");
        return -1;
    }
    try {
        ClogSilencer quiet;
        auto* sess = static_cast<tsr::models::StageSession*>(handle);
        if (attention_opt && attention_opt[0] != '\0') {
            nlohmann::json nj = {{"attention", std::string(attention_opt)}};
            sess->set_numerics(tsr::serve::parse_numerics(nj));
        } else {
            sess->set_numerics(tsr::serve::parse_numerics(nlohmann::json::object()));
        }
        sess->run(inputs_path, out_path);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in qf_cuda_session_run");
        return -2;
    }
}

void qf_cuda_session_close(void* handle) {
    if (!handle) return;
    auto* sess = static_cast<tsr::models::StageSession*>(handle);
    delete sess;
}

void qf_cuda_clear_cache() {
    tsr::models::Residency::instance().clear_unused();
}

int qf_cuda_serve_one(
    const char* specs_dir,
    const char* req_json,
    char* err_buf,
    size_t err_cap
) {
    try {
        ClogSilencer quiet;
        tsr::models::Residency::CacheLimits limits;
        limits.device_bytes = 8ULL * 1024 * 1024 * 1024;
        limits.pinned_bytes = 4ULL * 1024 * 1024 * 1024;
        tsr::models::Residency::instance().configure(limits);

        const tsr::serve::Registry registry = tsr::serve::Registry::scan(specs_dir);
        tsr::models::PipelineSessions pipelines(tsr::models::pipeline_table());
        std::istringstream in(std::string(req_json) + "\n");
        std::ostringstream out;
        tsr::serve::run_loop(in, out, registry, tsr::serve::EventFormat::Tessera, &pipelines);
        tsr::models::Residency::instance().clear_unused();

        const std::string out_str = out.str();
        std::istringstream lines(out_str);
        std::string line;
        while (std::getline(lines, line)) {
            if (line.empty()) continue;
            auto ev = nlohmann::json::parse(line, nullptr, false);
            if (!ev.is_discarded() && ev.value("type", "") == "error") {
                write_err(err_buf, err_cap, ev.value("message", line));
                return -1;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in qf_cuda_serve_one");
        return -2;
    }
}

}  // extern "C"
