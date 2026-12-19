/**
 * @file speech2text_api.hpp
 * @brief Defines binding to a Speech2Text class family usage over Python.
 **/

#ifndef SPEECH2TEXT_API_HPP_
#define SPEECH2TEXT_API_HPP_

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/generative/speech2text/speech2text.hpp"

#include "vdevice_api.hpp"

namespace anet_accel_rt {

class Speech2TextWrapper final {
public:
    static Speech2TextWrapper create(VDeviceWrapperPtr vdevice, const std::string &model_path);

    Speech2TextWrapper(std::unique_ptr<generative::Speech2Text> speech2text);

    std::string generate_all_text(py::array audio_data, const generative::Speech2TextGeneratorParams &generator_params,
        uint32_t timeout_ms);

    std::vector<generative::Speech2Text::SegmentInfo> generate_all_segments(py::array audio_data, const generative::Speech2TextGeneratorParams &generator_params,
        uint32_t timeout_ms);

    std::vector<int> tokenize(const std::string &text);
    generative::Speech2TextGeneratorParams create_generator_params();

    void release();

    static void bind(py::module &m);

private:
    std::unique_ptr<generative::Speech2Text> m_speech2text;
};

} // namespace anet_accel_rt

#endif /* SPEECH2TEXT_API_HPP_ */
