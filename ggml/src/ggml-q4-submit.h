#pragma once

#include "ggml-backend.h"
#include "ggml-q4-submission.hpp"

// Private bridge across the ggml-base library boundary.
namespace q4_submission {
GGML_API record current(ggml_backend_t backend, const ggml_cgraph * graph);
GGML_API ggml_status compute(ggml_backend_sched_t sched, ggml_cgraph * graph, const origin & source);
}
