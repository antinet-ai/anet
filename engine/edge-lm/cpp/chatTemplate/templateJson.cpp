#include "templateJson.h"

#include "templateEngine.hpp"

namespace anet_edge_lm::chat_template
{
namespace
{
std::string const kObjectOrderKey{template_engine::Renderer::object_order_key};
}

std::vector<std::string> templateObjectKeys(TemplateJson const& value)
{
    return value.is_object() ? template_engine::Renderer::object_keys(value) : std::vector<std::string>{};
}

size_t templateVisibleSize(TemplateJson const& value)
{
    if (value.is_object())
    {
        return templateObjectKeys(value).size();
    }
    if (value.is_string())
    {
        return value.get_ref<std::string const&>().size();
    }
    return value.is_array() ? value.size() : 0;
}

std::string templatePythonRepr(TemplateJson const& value)
{
    return template_engine::Renderer::python_repr(value);
}

std::string templatePythonString(TemplateJson const& value)
{
    return value.is_string() ? value.get<std::string>() : templatePythonRepr(value);
}

TemplateJson makeTemplateObject(std::initializer_list<std::pair<std::string, TemplateJson>> fields)
{
    TemplateJson result = TemplateJson::object();
    result[kObjectOrderKey] = TemplateJson::array();
    for (auto const& [key, value] : fields)
    {
        setTemplateObjectField(result, key, value);
    }
    return result;
}

void setTemplateObjectField(TemplateJson& object, std::string key, TemplateJson value)
{
    if (!object.is_object())
    {
        object = TemplateJson::object();
    }
    if (!object.contains(kObjectOrderKey) || !object.at(kObjectOrderKey).is_array())
    {
        TemplateJson order = TemplateJson::array();
        for (auto const& [existing, item] : object.items())
        {
            (void) item;
            if (existing != kObjectOrderKey)
            {
                order.push_back(existing);
            }
        }
        object[kObjectOrderKey] = std::move(order);
    }
    if (key != kObjectOrderKey && !object.contains(key))
    {
        object[kObjectOrderKey].push_back(key);
    }
    if (key != kObjectOrderKey)
    {
        object[std::move(key)] = std::move(value);
    }
}

TemplateJson preserveJsonOrder(nlohmann::ordered_json const& value)
{
    if (value.is_object())
    {
        TemplateJson result = makeTemplateObject();
        for (auto const& [key, item] : value.items())
        {
            setTemplateObjectField(result, key, preserveJsonOrder(item));
        }
        return result;
    }
    if (value.is_array())
    {
        TemplateJson result = TemplateJson::array();
        for (auto const& item : value)
        {
            result.push_back(preserveJsonOrder(item));
        }
        return result;
    }
    return TemplateJson::parse(value.dump());
}

} // namespace anet_edge_lm::chat_template
