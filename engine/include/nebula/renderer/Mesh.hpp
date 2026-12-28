#pragma once

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nebula {

// One vertex format for every mesh keeps the pipeline and shader simple.
// Colour is linear RGBA and multiplies the material albedo.
struct Vertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec4 color{1.0f};
    glm::vec2 uv{0.0f};
};

enum class Topology { TriangleList, LineList };

struct Bounds {
    glm::vec3 min{0.0f};
    glm::vec3 max{0.0f};
    [[nodiscard]] glm::vec3 center() const { return (min + max) * 0.5f; }
    [[nodiscard]] float radius() const { return glm::length(max - min) * 0.5f; }
};

// CPU-side geometry. The renderer uploads it to the GPU on first use and caches
// it by id; call touch() after editing vertices so it re-uploads.
struct MeshData {
    std::string name;
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices; // empty = non-indexed
    Topology topology = Topology::TriangleList;

    MeshData();
    explicit MeshData(std::string meshName);
    [[nodiscard]] std::uint64_t id() const { return id_; }
    [[nodiscard]] std::uint64_t version() const { return version_; }
    // Mark the vertices as changed. A version bump with unchanged
    // vertex/index counts is the dynamic-mesh contract (cloth/soft
    // bodies): the renderer streams the new vertices through its
    // per-frame ring buffer instead of reallocating. Changing the
    // counts (or the index contents) takes the synchronous re-upload
    // path with deferred retirement of the old buffers.
    void touch() { ++version_; }
    // Deep copy with a fresh id, so the renderer's GPU cache never confuses
    // the clone with the original (used by edit/play scene snapshots).
    [[nodiscard]] std::shared_ptr<MeshData> clone() const;
    [[nodiscard]] Bounds bounds() const;
    [[nodiscard]] std::size_t triangleCount() const;
    void computeNormals(); // smooth normals from indexed triangles

private:
    std::uint64_t id_;
    std::uint64_t version_ = 1;
};

using MeshPtr = std::shared_ptr<MeshData>;

// Procedural primitives, centred on the origin. Sizes are full extents in metres.
MeshPtr makePlane(float width = 1.0f, float depth = 1.0f);
MeshPtr makeCube(float size = 1.0f);
MeshPtr makeSphere(float radius = 0.5f, int segments = 32, int rings = 16);
MeshPtr makeCylinder(float radius = 0.5f, float height = 1.0f, int segments = 32);
MeshPtr makeCone(float radius = 0.5f, float height = 1.0f, int segments = 32);
// Editor helpers (line lists).
MeshPtr makeGrid(float extent = 20.0f, float step = 1.0f);
MeshPtr makeAxes(float length = 1.0f);
// By name, for scene files and the editor's create menu: plane/cube/sphere/
// cylinder/cone/grid/axes. Returns nullptr for an unknown name.
MeshPtr makePrimitive(const std::string& name);

} // namespace nebula
