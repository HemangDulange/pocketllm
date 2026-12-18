#pragma once
// Measures how fast an engine is.
#include "engine.h"

namespace pllm {

struct SpeedResult {
  double prompt = 0;      // tokens per second while reading a prompt
  double generation = 0;  // tokens per second while writing, one at a time
  double first_token = 0; // seconds from the start of the prompt to the first new token
};

// Reads prompt_tokens tokens, then generates `new_tokens` more. Returns the median of `runs` runs.
SpeedResult measure_speed(Engine& engine, int prompt_tokens, int new_tokens, int runs);

// Compares the kinds of speculation on a few typical tasks and prints a table. `draft` may be null.
void print_speculation_speed(const ModelFile& model, const ModelFile* draft, EngineOptions options, int tokens);

}  // namespace pllm
