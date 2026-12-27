# ADR 0002: Editor logic first, ImGui panels second

## Decision
Build the editor as a tested logic layer (`nebula::Editor`: selection,
picking, gizmo maths, hierarchy operations, runtime state) with the sandbox
keyboard/mouse as its first front-end. Dear ImGui panels come next and bind
to the same API.

## Why
- ImGui is a new dependency with SDL3+Vulkan backends; adding it in the same
  change as the first geometry/material/lighting pipeline would make failures
  impossible to attribute.
- Editor behaviour (picking maths, axis constraints, snapping, hierarchy
  rules) is where the bugs live, and it is testable without a GPU today.
- The build flow the owner verified on Windows/MinGW stays unchanged; ImGui
  will arrive as an opt-in CMake option so it can be evaluated before it
  becomes load-bearing.

## Consequences
No visual panels yet; hierarchy/inspector are console/title-bar driven in the
sandbox. Panel work must not bypass `Editor` — new operations land there
first with tests.
