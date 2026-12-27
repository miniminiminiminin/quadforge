#include "xatlas.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" {

struct QfXatlasResult {
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t atlas_width;
    uint32_t atlas_height;
    uint32_t chart_count;
    uint32_t* xrefs;      // [vertex_count] -> original vertex index
    float* uvs;           // [vertex_count * 2] -> normalized [0, 1] UV
    uint32_t* indices;    // [index_count]
};

int qf_xatlas_unwrap(
    const float* positions,
    uint32_t vertex_count,
    const uint32_t* indices,
    uint32_t index_count,
    uint32_t target_res,
    uint32_t padding,
    QfXatlasResult* out
) {
    if (!positions || !indices || !out || vertex_count == 0 || index_count == 0) {
        return -1;
    }
    std::memset(out, 0, sizeof(QfXatlasResult));

    xatlas::Atlas* atlas = xatlas::Create();
    if (!atlas) return -2;

    xatlas::MeshDecl decl;
    decl.vertexCount = vertex_count;
    decl.vertexPositionData = positions;
    decl.vertexPositionStride = sizeof(float) * 3;
    decl.indexCount = index_count;
    decl.indexData = indices;
    decl.indexFormat = xatlas::IndexFormat::UInt32;

    xatlas::AddMeshError err = xatlas::AddMesh(atlas, decl, 1);
    if (err != xatlas::AddMeshError::Success) {
        xatlas::Destroy(atlas);
        return -3;
    }

    xatlas::ChartOptions chart_opts;
    xatlas::PackOptions pack_opts;
    pack_opts.resolution = target_res;
    pack_opts.padding = padding;
    pack_opts.bilinear = true;
    pack_opts.blockAlign = false;

    xatlas::Generate(atlas, chart_opts, pack_opts);

    if (atlas->meshCount == 0 || atlas->width == 0 || atlas->height == 0) {
        xatlas::Destroy(atlas);
        return -4;
    }

    const xatlas::Mesh& m = atlas->meshes[0];
    out->vertex_count = m.vertexCount;
    out->index_count = m.indexCount;
    out->atlas_width = atlas->width;
    out->atlas_height = atlas->height;
    out->chart_count = m.chartCount;

    out->xrefs = static_cast<uint32_t*>(std::malloc(sizeof(uint32_t) * m.vertexCount));
    out->uvs = static_cast<float*>(std::malloc(sizeof(float) * 2 * m.vertexCount));
    out->indices = static_cast<uint32_t*>(std::malloc(sizeof(uint32_t) * m.indexCount));

    if (!out->xrefs || !out->uvs || !out->indices) {
        std::free(out->xrefs);
        std::free(out->uvs);
        std::free(out->indices);
        std::memset(out, 0, sizeof(QfXatlasResult));
        xatlas::Destroy(atlas);
        return -5;
    }

    const float inv_w = 1.0f / static_cast<float>(atlas->width);
    const float inv_h = 1.0f / static_cast<float>(atlas->height);
    for (uint32_t i = 0; i < m.vertexCount; ++i) {
        const xatlas::Vertex& v = m.vertexArray[i];
        out->xrefs[i] = v.xref;
        out->uvs[i * 2 + 0] = v.uv[0] * inv_w;
        out->uvs[i * 2 + 1] = v.uv[1] * inv_h;
    }
    std::memcpy(out->indices, m.indexArray, sizeof(uint32_t) * m.indexCount);

    xatlas::Destroy(atlas);
    return 0;
}

void qf_xatlas_free(QfXatlasResult* out) {
    if (!out) return;
    std::free(out->xrefs);
    std::free(out->uvs);
    std::free(out->indices);
    std::memset(out, 0, sizeof(QfXatlasResult));
}

} // extern "C"
