# Third-Party Notices

TuringServe is distributed under the Apache License 2.0 plus additional terms
for commercial use — see [LICENSE](LICENSE). TuringServe additions are
distributed under that repository [LICENSE](LICENSE), subject to the
third-party licenses below.

This repository is a fork of, and builds on, the open-source components listed
below. Those components remain under their own licenses. The Apache License 2.0
(and the additional commercial-use terms in `LICENSE`) apply only to the
original work of this repository's copyright holder, `Copyright 2026 Erhu Feng`,
and do not alter, restrict, or revoke the license grants of any third-party
component.

The full text of each license is stored under [`licenses/`](licenses/) or
alongside the component it covers.

---

## Inference engine

| Component | Upstream | License | License text |
|---|---|---|---|
| llama.cpp | https://github.com/ggml-org/llama.cpp | MIT | [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp) |
| llama.cpp-omni | https://github.com/OpenBMB/llama.cpp-omni | MIT | [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp) |
| ggml | https://github.com/ggml-org/ggml | MIT | [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp) |

The engine at the root of this repository (`src/`, `ggml/`, `common/`, `tools/`)
is derived from llama.cpp, llama.cpp-omni, and Mobiinfer-Android. The MIT license
requires the copyright and permission notices to be retained in all copies; they
are reproduced in full in [licenses/LICENSE-llamacpp](licenses/LICENSE-llamacpp).

    Copyright (c) 2023-2026 The ggml authors

## Vendored libraries

| Component | License | License text |
|---|---|---|
| cpp-httplib (`vendor/cpp-httplib`) | MIT | [vendor/cpp-httplib/LICENSE](vendor/cpp-httplib/LICENSE) |
| nlohmann/json (`vendor/nlohmann`) | MIT | [licenses/LICENSE-jsonhpp](licenses/LICENSE-jsonhpp) |
| libcurl | curl (MIT-like) | [licenses/LICENSE-curl](licenses/LICENSE-curl) |
| linenoise | BSD-2-Clause | [licenses/LICENSE-linenoise](licenses/LICENSE-linenoise) |
| miniaudio (`vendor/miniaudio`) | Public domain or MIT-0 | [vendor/miniaudio/miniaudio.h](vendor/miniaudio/miniaudio.h) (header footer) |
| minja (`vendor/minja`) | MIT | [vendor/minja/minja.hpp](vendor/minja/minja.hpp) (header notice) |
| stb_image (`vendor/stb`) | MIT or public domain | [vendor/stb/stb_image.h](vendor/stb/stb_image.h) (header footer) |
| subprocess.h (`vendor/sheredom`) | Public domain / Unlicense | [vendor/sheredom/subprocess.h](vendor/sheredom/subprocess.h) (header notice) |

Upstream MobiInfer-Android components that are not included in this repository
(such as the Android application, `gguf-py`, and the `stable-diffusion.cpp` image
submodule) remain governed by their respective upstream licenses if used
separately.

---

## Model weights

Model weights (GGUF / mmproj / CoreML and similar) are not distributed with this
repository. They are downloaded at runtime and are governed by the terms of
their respective publishers. They are not covered by the license of this
repository.
