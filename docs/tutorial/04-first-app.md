# 4. Your First 3D Application

The complete, compilable version lives in `examples/minimal/`. Copy that
folder, configure with CMake, and you have a project. The essence:

```cpp
#include "nebula/core/Application.hpp"
#include "nebula/core/Experiment.hpp"
#include "nebula/scene/Scene.hpp"

class MyExperiment final : public nebula::Experiment {
public:
    MyExperiment() {
        scene_.camera.transform.position = {0.0f, 1.6f, 5.0f};
        scene_.camera.lookAt({0.0f, 0.5f, 0.0f});

        nebula::Entity& cube = scene_.createPrimitive("Cube", {0.0f, 0.5f, 0.0f});
        cube.material.albedo = {0.80f, 0.35f, 0.20f, 1.0f}; // linear RGB
        cube_ = &cube;

        nebula::Light sun;               // directional by default
        sun.intensity = 2.5f;
        sun.direction = glm::normalize(glm::vec3{-0.4f, -1.0f, -0.3f});
        scene_.createLight("Sun", sun, {0.0f, 6.0f, 0.0f});
    }

    void fixedUpdate(double dt) override {          // simulation, 120 Hz
        const glm::quat turn =
            glm::angleAxis(static_cast<float>(dt * 0.8), glm::vec3{0.0f, 1.0f, 0.0f});
        cube_->transform.rotation = glm::normalize(turn * cube_->transform.rotation);
    }

    void render(nebula::FrameData& frame, double) override {
        scene_.buildFrame(frame, 16.0f / 9.0f, false); // aspect, editorMode
    }

private:
    nebula::Scene scene_;
    nebula::Entity* cube_ = nullptr;
};

int main() {
    nebula::Application application{nebula::ApplicationConfig{}};
    MyExperiment experiment;
    application.run(experiment);   // Space pause, N step, R reset, Esc quit
}
```

That is the whole loop: `Application` creates the window and Vulkan renderer,
`Experiment` is your seam, `Scene` holds objects, `buildFrame` hands the
renderer plain data. Everything else in this guide expands one of these pieces.
