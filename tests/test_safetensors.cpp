#include "safetensors.h"
#include "test.h"

using pllm::SafeTensors;

static std::string pack(const std::string& header, std::size_t data_bytes) {
  std::string s(8, '\0');
  const std::uint64_t n = header.size();
  std::memcpy(s.data(), &n, 8);
  s += header;
  for (std::size_t i = 0; i < data_bytes; ++i) s += static_cast<char>(i);
  return s;
}

static void body() {
  const test::TempDir dir;
  const std::string path = dir.file("t.safetensors");
  auto load = [&](const std::string& bytes) {
    test::write_file(path, bytes);
    return SafeTensors(path);
  };
  const std::string header =
      R"({"__metadata__":{"format":"pt"},"b":{"dtype":"F32","shape":[2],"data_offsets":[12,20]},"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}})";
  const std::string good = pack(header, 20);
  {
    const SafeTensors st = load(good);
    CHECK(st.tensors().size() == 2);
    CHECK(st.tensors()[0].name == "a");
    CHECK((st.info("a").shape == std::vector<std::uint64_t>{2, 3}));
    CHECK(st.bytes(st.info("b")).size() == 8 && st.bytes(st.info("b"))[0] == 12);
    CHECK(test::throws([&] { st.info("c"); }, "no tensor named c"));
  }

  auto bad = [&](const std::string& bytes, const char* message) {
    CHECK_MSG(test::throws([&] { load(bytes); }, message), message);
    CHECK_MSG(test::throws([&] { load(bytes); }, path), "the message names the file");
  };
  auto one = [&](const std::string& tensor, std::size_t data) { return pack("{\"x\":" + tensor + "}", data); };
  bad("", "too short");
  bad("1234567", "too short");
  bad(std::string(8, '\xFF'), "larger than 100 MB");
  bad(good.substr(0, 50), "cut off inside the header");
  bad(good.substr(0, good.size() - 1), "outside the file");
  bad(good + "x", "unexpected data at the end");
  bad(pack("[]", 0), "not an object");
  bad(pack("{\"a\"", 0), "JSON error");
  bad(one(R"({"dtype":"F99","shape":[1],"data_offsets":[0,4]})", 4), "unknown tensor type");
  bad(one(R"({"dtype":"F32","shape":[2],"data_offsets":[0,4]})", 4), "does not match its shape");
  bad(one(R"({"dtype":"F32","shape":[-1],"data_offsets":[0,4]})", 4), "negative");
  bad(one(R"({"dtype":"F32","shape":[1.5],"data_offsets":[0,4]})", 4), "not an integer");
  bad(one(R"({"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,4]})", 4), "too large");
  bad(one(R"({"dtype":"F32","shape":[1],"data_offsets":[4,0]})", 4), "outside the file");
  bad(one(R"({"dtype":"F32","shape":[1],"data_offsets":[0,4,8]})", 8), "two numbers");
  bad(one(R"({"dtype":"F32","shape":[1]})", 4), "data_offsets");
  bad(one(R"({"dtype":"F32","shape":[1],"data_offsets":[4,8]})", 8), "gap");
  bad(pack(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", 4), "overlaps");
  bad(pack(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", 2), "duplicate key");
  CHECK(test::throws([&] { SafeTensors(dir.file("missing")); }, "cannot open"));
  CHECK(test::throws([&] { SafeTensors(dir.path.string()); }));

  // Every truncation is reported, and no changed byte can make the reader touch foreign memory.
  for (std::size_t n = 0; n < good.size(); ++n) CHECK(test::throws([&] { load(good.substr(0, n)); }));
  std::mt19937 rng(2);
  for (int i = 0; i < 4000; ++i) {
    std::string s = good;
    for (unsigned k = rng() % 3 + 1; k; --k) s[rng() % (s.size() - 20)] = static_cast<char>(rng());
    try {
      const SafeTensors st = load(s);
      unsigned sum = 0;
      for (const auto& t : st.tensors())
        for (const std::uint8_t b : st.bytes(t)) sum += b;
      CHECK(sum <= 20 * 255);
    } catch (const pllm::Error&) {
      ++test::checks;
    }
  }
}
TEST_MAIN(body)
