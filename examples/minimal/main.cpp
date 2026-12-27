// The smallest useful Nebula program: a window, a scene, a camera, one lit
// cube. Copy this folder to start a new project; see docs/tutorial/04-first-app.md.
#include "nebula/core/Application.hpp"
#include "nebula/core/Experiment.hpp"
#include "nebula/scene/Scene.hpp"

#include <exception>
#include <cstdio>

namespace {

class MinimalExperiment final : public nebula::Experiment {
public:
    MinimalExperiment() {
        scene_.camera.transform.position = {0.0f, 1.6f, 5.0f};
        scene_.camera.lookAt({0.0f, 0.5f, 0.0f});

        nebula::Entity& ground = scene_.createPrimitive("Plane", {0.0f, 0.0f, 0.0f});
        ground.transform.scale = {20.0f, 1.0f, 20.0f};
        ground.material.albedo = {0.12f, 0.13f, 0.16f, 1.0f};

        cube_ = &scene_.createPrimitive("Cube", {0.0f, 0.5f, 0.0f});
        cube_->material.albedo = {0.80f, 0.35f, 0.20f, 1.0f};
        cube_->material.roughness = 0.4f;

        nebula::Light sun;
        sun.intensity = 2.5f;
        sun.direction = glm::normalize(glm::vec3{-0.4f, -1.0f, -0.3f});
        scene_.createLight("Sun", sun, {0.0f, 6.0f, 0.0f});
    }

    void fixedUpdate(double dt) override {
        const glm::quat turn =
            glm::angleAxis(static_cast<float>(dt * 0.8), glm::vec3{0.0f, 1.0f, 0.0f});
        cube_->transform.rotation = glm::normalize(turn * cube_->transform.rotation);
    }

    void render(nebula::FrameData& frame, double /*alpha*/) override {
        scene_.buildFrame(frame, 16.0f / 9.0f, false);
    }

private:
    nebula::Scene scene_;
    nebula::Entity* cube_ = nullptr;
};

} // namespace

int main() {
    try {
        nebula::Application application{nebula::ApplicationConfig{}};
        MinimalExperiment experiment;
        application.run(experiment);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
