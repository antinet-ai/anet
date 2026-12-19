#pragma once

#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace anet_edge_lm::chat_template
{

//! JSON representation used while rendering a provider chat template.
//!
//! The template engine retains pointers to object values while adding render-local
//! variables. Its data model therefore requires the stable references provided
//! by map-backed JSON; vector-backed ordered_json is not compatible.
using TemplateJson = nlohmann::json;

//! Construct a template-engine object from the supplied fields.
TemplateJson makeTemplateObject(std::initializer_list<std::pair<std::string, TemplateJson>> fields = {});

//! Insert or replace an object field without invalidating unrelated values.
void setTemplateObjectField(TemplateJson& object, std::string key, TemplateJson value);

//! Convert ordered checkpoint metadata while retaining its observable key order.
TemplateJson preserveJsonOrder(nlohmann::ordered_json const& value);

//! Return object keys in their provider-visible order.
std::vector<std::string> templateObjectKeys(TemplateJson const& value);

//! Return the size visible to Python-compatible Jinja helpers.
size_t templateVisibleSize(TemplateJson const& value);

//! Format a JSON value using Python's repr conventions used by provider Jinja.
std::string templatePythonRepr(TemplateJson const& value);

//! Format a JSON value using Python's string conventions used by provider Jinja.
std::string templatePythonString(TemplateJson const& value);

} // namespace anet_edge_lm::chat_template
