#pragma once
// Schemas of all shapes, used by the JSON tests.

namespace test {

inline constexpr const char* kSchemas[] = {
    R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0,"maximum":120}},"required":["name","age"]})",
    R"({"type":"object","properties":{"title":{"type":"string","maxLength":40},"tags":{"type":"array","items":{"type":"string","maxLength":12},"minItems":1,"maxItems":4},"done":{"type":"boolean"}},"required":["title","done"]})",
    R"({"type":"array","items":{"type":"integer","minimum":-5,"maximum":17},"minItems":2,"maxItems":6})",
    R"({"type":"string","minLength":3,"maxLength":10})",
    R"({"type":"integer","minimum":1000,"maximum":1005})",
    R"({"type":"integer","maximum":-7,"minimum":-1234})",
    R"({"type":"number"})",
    R"({"type":"boolean"})",
    R"({"enum":["red","green","blue",42,null,{"a":[1]}]})",
    R"({"type":["string","null"],"maxLength":8})",
    R"({"type":"object","properties":{"city":{"enum":["Paris","Rome","Parma","Oslo"]},"temperature":{"type":"number"},"unit":{"const":"C"}},"required":["city","temperature","unit"],"additionalProperties":false})",
    R"({"type":"object","properties":{"a":{"type":"integer"},"ab":{"type":"integer"},"abc":{"type":"null"}}})",
    R"({"type":"object","properties":{}})",
    R"({"$defs":{"node":{"type":"object","properties":{"value":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["value","next"]}},"$ref":"#/$defs/node"})",
    R"({"definitions":{"tree":{"type":"object","properties":{"name":{"type":"string","maxLength":6},"children":{"type":"array","items":{"$ref":"#/definitions/tree"},"maxItems":2}},"required":["name"]}},"type":"array","items":{"$ref":"#/definitions/tree"},"minItems":1,"maxItems":3})",
    R"({"anyOf":[{"type":"object","properties":{"kind":{"const":"circle"},"radius":{"type":"number"}},"required":["kind","radius"]},{"type":"object","properties":{"kind":{"const":"square"},"side":{"type":"number"}},"required":["kind","side"]}]})",
    R"({"type":"object","properties":{"caf\u00e9 \"x\"":{"type":"string","maxLength":5},"\n":{"type":"boolean"}},"required":["caf\u00e9 \"x\"","\n"]})",
    R"({"type":"array","items":{"type":"array","items":{"type":"array","items":{"type":"boolean"},"maxItems":2},"maxItems":2},"minItems":1})",
    R"({"title":"Recipe","description":"a dish","type":"object","properties":{"dish":{"type":"string"},"minutes":{"type":"integer","minimum":1,"maximum":600},"ingredients":{"type":"array","items":{"type":"object","properties":{"item":{"type":"string","maxLength":20},"grams":{"type":"integer","minimum":1,"maximum":2000}},"required":["item","grams"]},"minItems":2,"maxItems":5},"vegetarian":{"type":"boolean"}},"required":["dish","minutes","ingredients","vegetarian"]})",
    R"({"type":"array","items":{"anyOf":[{"type":"integer"},{"type":"number"},{"type":"string","maxLength":4},{"type":"string","maxLength":9}]},"maxItems":5})",
};

}  // namespace test
