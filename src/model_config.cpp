#include "model_config.h"

#include "error.h"
#include "json.h"
#include "mapped_file.h"

namespace pllm {

void ModelConfig::check() const {
  auto in_range = [](const char* name, int v, int max) {
    if (v < 1 || v > max) throw Error(std::string("model setting ") + name + " = " + std::to_string(v) + " is out of range");
  };
  in_range("vocab_size", vocab, 65536);
  in_range("hidden_size", hidden, 16384);
  in_range("intermediate_size", intermediate, 65536);
  in_range("num_hidden_layers", layers, 256);
  in_range("num_attention_heads", heads, 256);
  in_range("num_key_value_heads", kv_heads, heads);
  in_range("max_position_embeddings", max_context, 1 << 24);
  if (hidden % heads != 0 || heads % kv_heads != 0 || head_dim() % 2 != 0) throw Error("model head sizes do not divide evenly");
  if (!(rope_theta > 1.0f && rope_theta < 1e9f) || !(norm_eps > 0.0f && norm_eps < 0.1f)) throw Error("model rope_theta or norm_eps is out of range");
}

ModelConfig ModelConfig::from_hf_json(const std::string& path) {
  const MappedFile file(path);
  try {
    const Json j = Json::parse(file.text());
    auto integer = [&](const char* key) {
      const std::int64_t v = j.at(key).as_int();
      if (v < 0 || v > 1 << 30) throw Error(std::string(key) + " is out of range");
      return static_cast<int>(v);
    };
    auto off = [&](const char* key) {
      const Json* v = j.find(key);
      if (v && !v->is_null() && !(v->is_bool() && !v->as_bool())) throw Error(std::string(key) + " is not supported");
    };
    if (j.at("model_type").as_string() != "llama" || j.at("hidden_act").as_string() != "silu") throw Error("only Llama models with SiLU are supported");
    if (!j.at("tie_word_embeddings").as_bool()) throw Error("only models with tied word embeddings are supported");
    for (const char* key : {"rope_scaling", "attention_bias", "mlp_bias", "rope_interleaved"}) off(key);
    ModelConfig c;
    c.vocab = integer("vocab_size");
    c.hidden = integer("hidden_size");
    c.intermediate = integer("intermediate_size");
    c.layers = integer("num_hidden_layers");
    c.heads = integer("num_attention_heads");
    c.kv_heads = integer("num_key_value_heads");
    c.max_context = integer("max_position_embeddings");
    c.rope_theta = static_cast<float>(j.at("rope_theta").as_double());
    c.norm_eps = static_cast<float>(j.at("rms_norm_eps").as_double());
    c.check();
    return c;
  } catch (const Error& e) {
    throw Error("cannot load " + path + ": " + e.what());
  }
}

}  // namespace pllm
