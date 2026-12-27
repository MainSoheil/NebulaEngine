# 0001 – Foundation decisions

| Decision | Why | Cost / revisit when |
|---|---|---|
| Vulkan 1.3 baseline | dynamic rendering and synchronization2 are core: no render pass or framebuffer objects, clearer barriers | very old GPUs are excluded |
| Load Vulkan through SDL; link headers only | no MSVC `.lib` / MinGW `.dll.a` mismatch | none expected |
| No vcpkg (empty manifest removed) | SDL3 and the SDK are installed by hand; two mechanisms would conflict | when dependencies multiply |
| Own logger and test macro | nothing to install | spdlog or Catch2 when they earn it |
| One queue family for graphics and present | true on desktop GPUs; avoids ownership transfers | dedicated compute or transfer queues |
| Static MinGW runtime | avoids wrong `libstdc++-6.dll` found on `PATH` | if the engine becomes a DLL |
| SDL headers on `-I` | the SDK's `Include` may hold a second `SDL3/` folder | – |
| Console executable | log and validation output stay visible | a shipping build |
