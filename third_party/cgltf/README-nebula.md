# cgltf (vendored)

- **What:** cgltf 1.15, a single-file glTF 2.0 parser written in C99.
- **Source:** https://github.com/jkuhlmann/cgltf (`cgltf.h` and `LICENSE`
  taken from the `master` branch, unmodified).
- **License:** MIT, see `LICENSE` (also at the end of `cgltf.h`).
- **Why:** glTF parsing (JSON, GLB container, accessors, sparse data,
  extensions) is a large, fiddly surface; Nebula's learning budget belongs
  to the renderer. cgltf is the same "vendor one header, hide it in one
  translation unit" pattern as stb_image (ADR 0004). Only
  `engine/src/assets/ModelImporter.cpp` includes it, with
  `CGLTF_IMPLEMENTATION` defined there and its warnings silenced locally;
  nothing outside that file knows cgltf exists.

To update: download the new `cgltf.h`/`LICENSE` over these files, note the
version here, and re-run the engine tests (the importer tests cover the
sample model, GLB, external buffers/textures and error paths).
