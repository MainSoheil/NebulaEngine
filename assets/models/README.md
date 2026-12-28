# Sample models

`nebula-sample.gltf` is Nebula's glTF importer sample and test fixture: a
crate (two primitives) and a glass prism under one root node, with packed
ORM, normal, emissive and alpha-blended materials. Everything (buffer and
PNG textures) is embedded as data URIs, so the single text file is
self-contained.

It is generated, not hand-edited. Regenerate with:

```
python3 tools/generate_sample_model.py
```

The generator is standard-library only and deterministic, so regenerating
an unchanged sample produces no diff.
