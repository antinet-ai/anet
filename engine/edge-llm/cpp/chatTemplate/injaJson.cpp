#include "injaJson.h"

#include <inja/inja.hpp>

namespace anet_edge_llm::chat_template
{
namespace
{
std::string const kObjectOrderKey{inja::Renderer::object_order_key};
}

std::vector<std::string> injaObjectKeys(InjaJson const& value)
{
    return value.is_object() ? inja::Renderer::object_keys(value) : std::vector<std::string>{};
}

size_t injaVisibleSize(InjaJson const& value)
{
    if (value.is_object())
    {
        return injaObjectKeys(value).size();
    }
    if (value.is_string())
    {
        return value.get_ref<std::string const&>().size();
    }
    return value.is_array() ? value.size() : 0;
}

std::string injaPythonRepr(InjaJson const& value)
{
    return inja::Renderer::python_repr(value);
}

std::string injaPythonString(InjaJson const& value)
{
    return value.is_string() ? value.get<std::string>() : injaPythonRepr(value);
}

InjaJson makeInjaObject(std::initializer_list<std::pair<std::string, InjaJson>> fields)
{
    InjaJson result = InjaJson::object();
    result[kObjectOrderKey] = InjaJson::array();
    for (auto const& [key, value] : fields)
    {
        setInjaObjectField(result, key, value);
    }
    return result;
}

void setInjaObjectField(InjaJson& object, std::string key, InjaJson value)
{
    if (!object.is_object())
    {
        object = InjaJson::object();
    }
    if (!object.contains(kObjectOrderKey) || !object.at(kObjectOrderKey).is_array())
    {
        InjaJson order = InjaJson::array();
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

InjaJson preserveJsonOrder(nlohmann::ordered_json const& value)
{
    if (value.is_object())
    {
        InjaJson result = makeInjaObject();
        for (auto const& [key, item] : value.items())
        {
            setInjaObjectField(result, key, preserveJsonOrder(item));
        }
        return result;
    }
    if (value.is_array())
    {
        InjaJson result = InjaJson::array();
        for (auto const& item : value)
        {
            result.push_back(preserveJsonOrder(item));
        }
        return result;
    }
    return InjaJson::parse(value.dump());
}

} // namespace anet_edge_llm::chat_template
