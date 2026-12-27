/* SPDX-FileCopyrightText: 2019 Blender Authors
 * SPDX-FileCopyrightText: 2026 QuadForge Contributors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "optimizer.hpp"
#include "parametrizer.hpp"

using namespace qflow;

namespace {

struct ObjVertex {
    uint32_t p = static_cast<uint32_t>(-1);
    ObjVertex() = default;
    explicit ObjVertex(uint32_t pi) : p(pi) {}
    bool operator==(const ObjVertex& v) const { return v.p == p; }
};

struct ObjVertexHash {
    std::size_t operator()(const ObjVertex& v) const {
        return std::hash<uint32_t>()(v.p);
    }
};

using VertexMap = std::unordered_map<ObjVertex, uint32_t, ObjVertexHash>;

} // namespace

extern "C" {

struct QfQuadriflowResult {
    uint32_t vertex_count;
    uint32_t quad_count;
    float* vertices; // [vertex_count * 3]
    uint32_t* quads; // [quad_count * 4]
};

int qf_quadriflow_remesh(
    const float* verts,
    uint32_t totverts,
    const uint32_t* faces,
    uint32_t totfaces,
    int target_faces,
    int preserve_sharp,
    int preserve_boundary,
    int adaptive_scale,
    int minimum_cost_flow,
    int aggressive_sat,
    int rng_seed,
    QfQuadriflowResult* out
) {
    if (!verts || !faces || !out || totverts == 0 || totfaces == 0 || target_faces <= 0) {
        return -1;
    }
    std::memset(out, 0, sizeof(QfQuadriflowResult));

    try {
        Parametrizer field;
        field.flag_preserve_sharp = preserve_sharp ? 1 : 0;
        field.flag_preserve_boundary = preserve_boundary ? 1 : 0;
        field.flag_adaptive_scale = adaptive_scale ? 1 : 0;
        field.flag_minimum_cost_flow = minimum_cost_flow ? 1 : 0;
        field.flag_aggresive_sat = aggressive_sat ? 1 : 0;
        if (rng_seed != 0) {
            field.hierarchy.rng_seed = rng_seed;
        }

        std::vector<Vector3d> positions;
        positions.reserve(totverts);
        for (uint32_t i = 0; i < totverts; ++i) {
            positions.emplace_back(
                static_cast<double>(verts[i * 3 + 0]),
                static_cast<double>(verts[i * 3 + 1]),
                static_cast<double>(verts[i * 3 + 2])
            );
        }

        VertexMap vertex_map;
        vertex_map.reserve(totverts);
        std::vector<uint32_t> indices;
        indices.reserve(totfaces * 3);
        std::vector<ObjVertex> vertices;
        vertices.reserve(totverts);

        for (uint32_t q = 0; q < totfaces; ++q) {
            uint32_t tri[3] = { faces[q * 3 + 0], faces[q * 3 + 1], faces[q * 3 + 2] };
            for (int i = 0; i < 3; ++i) {
                ObjVertex v(tri[i]);
                auto it = vertex_map.find(v);
                if (it == vertex_map.end()) {
                    uint32_t id = static_cast<uint32_t>(vertices.size());
                    vertex_map[v] = id;
                    indices.push_back(id);
                    vertices.push_back(v);
                } else {
                    indices.push_back(it->second);
                }
            }
        }

        field.F.resize(3, indices.size() / 3);
        std::memcpy(field.F.data(), indices.data(), sizeof(uint32_t) * indices.size());

        field.V.resize(3, vertices.size());
        for (uint32_t i = 0; i < vertices.size(); ++i) {
            field.V.col(i) = positions.at(vertices[i].p);
        }

        field.NormalizeMesh();
        field.Initialize(target_faces);

        if (field.flag_preserve_boundary) {
            Hierarchy& mRes = field.hierarchy;
            mRes.clearConstraints();
            for (uint32_t i = 0; i < 3 * static_cast<uint32_t>(mRes.mF.cols()); ++i) {
                if (mRes.mE2E[i] == -1) {
                    uint32_t i0 = mRes.mF(i % 3, i / 3);
                    uint32_t i1 = mRes.mF((i + 1) % 3, i / 3);
                    Vector3d p0 = mRes.mV[0].col(i0);
                    Vector3d p1 = mRes.mV[0].col(i1);
                    Vector3d edge = p1 - p0;
                    if (edge.squaredNorm() > 0.0) {
                        edge.normalize();
                        mRes.mCO[0].col(i0) = p0;
                        mRes.mCO[0].col(i1) = p1;
                        mRes.mCQ[0].col(i0) = edge;
                        mRes.mCQ[0].col(i1) = edge;
                        mRes.mCQw[0][i0] = 1.0;
                        mRes.mCQw[0][i1] = 1.0;
                        mRes.mCOw[0][i0] = 1.0;
                        mRes.mCOw[0][i1] = 1.0;
                    }
                }
            }
            mRes.propagateConstraints();
        }

        Optimizer::optimize_orientations(field.hierarchy);
        field.ComputeOrientationSingularities();

        if (field.flag_adaptive_scale == 1) {
            field.EstimateSlope();
        }
        Optimizer::optimize_scale(field.hierarchy, field.rho, field.flag_adaptive_scale);
        field.flag_adaptive_scale = 1;

        Optimizer::optimize_positions(field.hierarchy, field.flag_adaptive_scale);
        field.ComputePositionSingularities();

        if (!field.ComputeIndexMap()) {
            return -2;
        }

        const uint32_t nv = static_cast<uint32_t>(field.O_compact.size());
        const uint32_t nf = static_cast<uint32_t>(field.F_compact.size());
        if (nv == 0 || nf == 0) {
            return -3;
        }

        out->vertex_count = nv;
        out->quad_count = nf;
        out->vertices = static_cast<float*>(std::malloc(sizeof(float) * 3 * nv));
        out->quads = static_cast<uint32_t*>(std::malloc(sizeof(uint32_t) * 4 * nf));
        if (!out->vertices || !out->quads) {
            std::free(out->vertices);
            std::free(out->quads);
            std::memset(out, 0, sizeof(QfQuadriflowResult));
            return -4;
        }

        for (uint32_t i = 0; i < nv; ++i) {
            Vector3d t = field.O_compact[i] * field.normalize_scale + field.normalize_offset;
            out->vertices[i * 3 + 0] = static_cast<float>(t[0]);
            out->vertices[i * 3 + 1] = static_cast<float>(t[1]);
            out->vertices[i * 3 + 2] = static_cast<float>(t[2]);
        }
        for (uint32_t i = 0; i < nf; ++i) {
            out->quads[i * 4 + 0] = static_cast<uint32_t>(field.F_compact[i][0]);
            out->quads[i * 4 + 1] = static_cast<uint32_t>(field.F_compact[i][1]);
            out->quads[i * 4 + 2] = static_cast<uint32_t>(field.F_compact[i][2]);
            out->quads[i * 4 + 3] = static_cast<uint32_t>(field.F_compact[i][3]);
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

void qf_quadriflow_free(QfQuadriflowResult* out) {
    if (!out) return;
    std::free(out->vertices);
    std::free(out->quads);
    std::memset(out, 0, sizeof(QfQuadriflowResult));
}

} // extern "C"
