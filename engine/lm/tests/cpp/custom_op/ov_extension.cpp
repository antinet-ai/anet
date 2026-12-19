#include <memory>
#include <openvino/core/extension.hpp>
#include <openvino/core/op_extension.hpp>
#include <openvino/frontend/extension.hpp>
#include <vector>

#include "custom_add.hpp"

OPENVINO_CREATE_EXTENSIONS(std::vector<ov::Extension::Ptr>({
    // Register operation
    std::make_shared<ov::OpExtension<TemplateExtension::MyAdd>>(),
    std::make_shared<ov::frontend::OpExtension<TemplateExtension::MyAdd>>(),
}));
