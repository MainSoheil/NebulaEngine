#include "nebula/renderer/Mesh.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

namespace nebula {
namespace {

std::uint64_t nextMeshId() {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1);
}

void addQuad(MeshData& mesh, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d, glm::vec3 normal,
             glm::vec4 color = glm::vec4{1.0f}) {
    // a-b-c-d around the quad, counter-clockwise seen from the normal side.
    const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({a, normal, color, {0.0f, 1.0f}});
    mesh.vertices.push_back({b, normal, color, {1.0f, 1.0f}});
    mesh.vertices.push_back({c, normal, color, {1.0f, 0.0f}});
    mesh.vertices.push_back({d, normal, color, {0.0f, 0.0f}});
    mesh.indices.insert(mesh.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
}

} // namespace

MeshData::MeshData() : id_(nextMeshId()) {}
MeshData::MeshData(std::string meshName) : name(std::move(meshName)), id_(nextMeshId()) {}

std::shared_ptr<MeshData> MeshData::clone() const {
    auto copy = std::make_shared<MeshData>(name); // fresh id from the constructor
    copy->vertices = vertices;
    copy->indices = indices;
    copy->topology = topology;
    return copy;
}

Bounds MeshData::bounds() const {
    if (vertices.empty()) return {};
    Bounds result{vertices.front().position, vertices.front().position};
    for (const Vertex& v : vertices) {
        result.min = glm::min(result.min, v.position);
        result.max = glm::max(result.max, v.position);
    }
    return result;
}

std::size_t MeshData::triangleCount() const {
    if (topology != Topology::TriangleList) return 0;
    return (indices.empty() ? vertices.size() : indices.size()) / 3;
}

void MeshData::computeNormals() {
    for (Vertex& v : vertices) v.normal = glm::vec3{0.0f};
    const auto accumulate = [this](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        const glm::vec3 ab = vertices[b].position - vertices[a].position;
        const glm::vec3 ac = vertices[c].position - vertices[a].position;
        const glm::vec3 n = glm::cross(ab, ac); // magnitude = 2 * area: big faces weigh more
        vertices[a].normal += n;
        vertices[b].normal += n;
        vertices[c].normal += n;
    };
    if (!indices.empty()) {
        for (std::size_t i = 0; i + 2 < indices.size(); i += 3)
            accumulate(indices[i], indices[i + 1], indices[i + 2]);
    } else {
        for (std::size_t i = 0; i + 2 < vertices.size(); i += 3)
            accumulate(static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i + 1),
                       static_cast<std::uint32_t>(i + 2));
    }
    for (Vertex& v : vertices) {
        const float length = glm::length(v.normal);
        v.normal = length > 1e-8f ? v.normal / length : glm::vec3{0.0f, 1.0f, 0.0f};
    }
    touch();
}

MeshPtr makePlane(float width, float depth) {
    auto mesh = std::make_shared<MeshData>("Plane");
    const float x = width * 0.5f;
    const float z = depth * 0.5f;
    addQuad(*mesh, {-x, 0.0f, z}, {x, 0.0f, z}, {x, 0.0f, -z}, {-x, 0.0f, -z}, {0.0f, 1.0f, 0.0f});
    return mesh;
}

MeshPtr makeCube(float size) {
    auto mesh = std::make_shared<MeshData>("Cube");
    const float h = size * 0.5f;
    // One quad per face with its own vertices, so normals stay flat per face.
    addQuad(*mesh, {-h, -h, h}, {h, -h, h}, {h, h, h}, {-h, h, h}, {0.0f, 0.0f, 1.0f});   // +Z
    addQuad(*mesh, {h, -h, -h}, {-h, -h, -h}, {-h, h, -h}, {h, h, -h}, {0.0f, 0.0f, -1.0f}); // -Z
    addQuad(*mesh, {h, -h, h}, {h, -h, -h}, {h, h, -h}, {h, h, h}, {1.0f, 0.0f, 0.0f});   // +X
    addQuad(*mesh, {-h, -h, -h}, {-h, -h, h}, {-h, h, h}, {-h, h, -h}, {-1.0f, 0.0f, 0.0f}); // -X
    addQuad(*mesh, {-h, h, h}, {h, h, h}, {h, h, -h}, {-h, h, -h}, {0.0f, 1.0f, 0.0f});   // +Y
    addQuad(*mesh, {-h, -h, -h}, {h, -h, -h}, {h, -h, h}, {-h, -h, h}, {0.0f, -1.0f, 0.0f}); // -Y
    return mesh;
}

MeshPtr makeSphere(float radius, int segments, int rings) {
    auto mesh = std::make_shared<MeshData>("Sphere");
    segments = std::max(segments, 3);
    rings = std::max(rings, 2);
    for (int ring = 0; ring <= rings; ++ring) {
        const float v = static_cast<float>(ring) / static_cast<float>(rings);
        const float phi = v * glm::pi<float>(); // 0 at top pole
        for (int seg = 0; seg <= segments; ++seg) {
            const float u = static_cast<float>(seg) / static_cast<float>(segments);
            const float theta = u * glm::two_pi<float>();
            const glm::vec3 dir{std::sin(phi) * std::sin(theta), std::cos(phi),
                                std::sin(phi) * std::cos(theta)};
            mesh->vertices.push_back({dir * radius, dir, glm::vec4{1.0f}, {u, 1.0f - v}});
        }
    }
    const int stride = segments + 1;
    for (int ring = 0; ring < rings; ++ring) {
        for (int seg = 0; seg < segments; ++seg) {
            const auto a = static_cast<std::uint32_t>(ring * stride + seg);
            const auto b = a + 1;
            const auto c = a + static_cast<std::uint32_t>(stride);
            const auto d = c + 1;
            mesh->indices.insert(mesh->indices.end(), {a, c, b, b, c, d});
        }
    }
    return mesh;
}

namespace {

MeshPtr makeLathe(const char* name, float radius, float height, int segments, bool cone) {
    auto mesh = std::make_shared<MeshData>(name);
    segments = std::max(segments, 3);
    const float half = height * 0.5f;
    const float topRadius = cone ? 0.0f : radius;
    // Side: two rings of vertices with analytic normals.
    const float slope = cone ? radius / height : 0.0f;
    for (int i = 0; i <= segments; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(segments);
        const float theta = u * glm::two_pi<float>();
        const glm::vec3 radial{std::sin(theta), 0.0f, std::cos(theta)};
        const glm::vec3 normal = glm::normalize(radial + glm::vec3{0.0f, slope, 0.0f});
        mesh->vertices.push_back(
            {radial * radius + glm::vec3{0.0f, -half, 0.0f}, normal, glm::vec4{1.0f}, {u, 0.0f}});
        mesh->vertices.push_back({radial * topRadius + glm::vec3{0.0f, half, 0.0f}, normal,
                                  glm::vec4{1.0f}, {u, 1.0f}});
    }
    for (int i = 0; i < segments; ++i) {
        const auto a = static_cast<std::uint32_t>(i * 2);
        mesh->indices.insert(mesh->indices.end(), {a, a + 2, a + 1, a + 1, a + 2, a + 3});
    }
    // Caps as triangle fans around a centre vertex.
    const auto addCap = [&mesh, segments, radius](float y, glm::vec3 normal, bool flip) {
        const auto centre = static_cast<std::uint32_t>(mesh->vertices.size());
        mesh->vertices.push_back({{0.0f, y, 0.0f}, normal, glm::vec4{1.0f}, {0.5f, 0.5f}});
        for (int i = 0; i <= segments; ++i) {
            const float theta =
                static_cast<float>(i) / static_cast<float>(segments) * glm::two_pi<float>();
            const glm::vec3 p{std::sin(theta) * radius, y, std::cos(theta) * radius};
            mesh->vertices.push_back({p, normal, glm::vec4{1.0f}, {0.5f + p.x, 0.5f + p.z}});
        }
        for (int i = 0; i < segments; ++i) {
            const auto a = centre + 1 + static_cast<std::uint32_t>(i);
            if (flip)
                mesh->indices.insert(mesh->indices.end(), {centre, a + 1, a});
            else
                mesh->indices.insert(mesh->indices.end(), {centre, a, a + 1});
        }
    };
    addCap(-half, {0.0f, -1.0f, 0.0f}, true);
    if (!cone) addCap(half, {0.0f, 1.0f, 0.0f}, false);
    return mesh;
}

} // namespace

MeshPtr makeCylinder(float radius, float height, int segments) {
    return makeLathe("Cylinder", radius, height, segments, false);
}

MeshPtr makeCone(float radius, float height, int segments) {
    return makeLathe("Cone", radius, height, segments, true);
}

MeshPtr makeGrid(float extent, float step) {
    auto mesh = std::make_shared<MeshData>("Grid");
    mesh->topology = Topology::LineList;
    const glm::vec4 minor{0.16f, 0.18f, 0.22f, 1.0f};
    const glm::vec4 axisX{0.55f, 0.16f, 0.16f, 1.0f};
    const glm::vec4 axisZ{0.16f, 0.28f, 0.60f, 1.0f};
    const int lines = static_cast<int>(extent / step);
    for (int i = -lines; i <= lines; ++i) {
        const float p = static_cast<float>(i) * step;
        const glm::vec4 colorX = i == 0 ? axisZ : minor;
        const glm::vec4 colorZ = i == 0 ? axisX : minor;
        mesh->vertices.push_back({{p, 0.0f, -extent}, {0.0f, 1.0f, 0.0f}, colorX, {0.0f, 0.0f}});
        mesh->vertices.push_back({{p, 0.0f, extent}, {0.0f, 1.0f, 0.0f}, colorX, {0.0f, 0.0f}});
        mesh->vertices.push_back({{-extent, 0.0f, p}, {0.0f, 1.0f, 0.0f}, colorZ, {0.0f, 0.0f}});
        mesh->vertices.push_back({{extent, 0.0f, p}, {0.0f, 1.0f, 0.0f}, colorZ, {0.0f, 0.0f}});
    }
    return mesh;
}

MeshPtr makeAxes(float length) {
    auto mesh = std::make_shared<MeshData>("Axes");
    mesh->topology = Topology::LineList;
    const auto line = [&mesh](glm::vec3 to, glm::vec4 color) {
        mesh->vertices.push_back({{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, color, {0.0f, 0.0f}});
        mesh->vertices.push_back({to, {0.0f, 1.0f, 0.0f}, color, {0.0f, 0.0f}});
    };
    line({length, 0.0f, 0.0f}, {0.9f, 0.2f, 0.2f, 1.0f});
    line({0.0f, length, 0.0f}, {0.2f, 0.9f, 0.2f, 1.0f});
    line({0.0f, 0.0f, length}, {0.25f, 0.45f, 1.0f, 1.0f});
    return mesh;
}

MeshPtr makePrimitive(const std::string& name) {
    if (name == "Plane") return makePlane();
    if (name == "Cube") return makeCube();
    if (name == "Sphere") return makeSphere();
    if (name == "Cylinder") return makeCylinder();
    if (name == "Cone") return makeCone();
    if (name == "Grid") return makeGrid();
    if (name == "Axes") return makeAxes();
    return nullptr;
}

} // namespace nebula
