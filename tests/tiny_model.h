#pragma once
// Writes a small random model in Hugging Face format, for tests that need no real weights.
#include "float16.h"
#include "json.h"
#include "test.h"

namespace test {

inline std::uint16_t to_bf16(float f) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(f) >> 16); }

struct TinyModel {
  static constexpr int hidden = 64, intermediate = 96, layers = 2, heads = 4, kv_heads = 2, vocab = 49152;
  std::string dir;

  TinyModel(const TempDir& temp, const std::string& name, unsigned seed = 1) : dir(temp.file(name)) {
    std::filesystem::create_directories(dir);
    std::filesystem::copy_file(models_dir + "/SmolLM2-135M-Instruct/tokenizer.json", dir + "/tokenizer.json");
    write_file(dir + "/config.json",
               R"({"model_type":"llama","hidden_act":"silu","tie_word_embeddings":true,"vocab_size":49152,"hidden_size":64,"intermediate_size":96,)"
               R"("num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":4096,"rope_theta":10000.0,"rms_norm_eps":1e-05})");
    std::mt19937 rng(seed);
    std::string data;
    pllm::Json::Object header;
    auto tensor = [&](const std::string& tensor_name, std::vector<int> shape, bool norm) {
      std::size_t count = 1;
      pllm::Json::Array dims;
      for (const int d : shape) count *= static_cast<std::size_t>(d), dims.emplace_back(d);
      const auto begin = static_cast<std::int64_t>(data.size());
      for (std::size_t i = 0; i < count; ++i) {
        // A sum of three uniform values is close enough to a normal distribution.
        float v = 0;
        for (int k = 0; k < 3; ++k) v += static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
        const std::uint16_t b = to_bf16(norm ? 1.0f + 0.2f * v : 0.12f * v);
        data.append(reinterpret_cast<const char*>(&b), 2);
      }
      header.emplace_back(tensor_name, pllm::Json::Object{{"dtype", "BF16"}, {"shape", dims}, {"data_offsets", pllm::Json::Array{begin, static_cast<std::int64_t>(data.size())}}});
    };
    tensor("model.embed_tokens.weight", {vocab, hidden}, false);
    for (int i = 0; i < layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i) + ".";
      const int kv = hidden / heads * kv_heads;
      tensor(p + "input_layernorm.weight", {hidden}, true);
      tensor(p + "self_attn.q_proj.weight", {hidden, hidden}, false);
      tensor(p + "self_attn.k_proj.weight", {kv, hidden}, false);
      tensor(p + "self_attn.v_proj.weight", {kv, hidden}, false);
      tensor(p + "self_attn.o_proj.weight", {hidden, hidden}, false);
      tensor(p + "post_attention_layernorm.weight", {hidden}, true);
      tensor(p + "mlp.gate_proj.weight", {intermediate, hidden}, false);
      tensor(p + "mlp.up_proj.weight", {intermediate, hidden}, false);
      tensor(p + "mlp.down_proj.weight", {hidden, intermediate}, false);
    }
    tensor("model.norm.weight", {hidden}, true);
    const std::string json = pllm::Json(header).dump();
    std::string bytes(8, '\0');
    const std::uint64_t n = json.size();
    std::memcpy(bytes.data(), &n, 8);
    write_file(dir + "/model.safetensors", bytes + json + data);
  }
};

}  // namespace test
