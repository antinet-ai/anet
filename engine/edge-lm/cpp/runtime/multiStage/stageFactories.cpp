#include "runtime/multiStage/stageRegistry.h"

#include "multimodal/minimax_h3/minimaxH3Stages.h"
#include "multimodal/qwen3_omni/code2WavStage.h"
#include "multimodal/qwen3_omni/talkerRunner.h"
#include "runtime/llmRunner.h"

namespace anet_edge_lm
{
namespace rt
{
namespace multiStage
{

/*!
 * @brief Every runner this library ships, its declaration next to its factory.
 *
 * The only translation unit that names a concrete runner. Its references are also what keep each
 * runner's object file in a static link.
 */
StageRegistry const& builtinRunners()
{
    static StageRegistry const sRunners{
        {llmRunnerDeclaration(), &createLanguageModelRunner},
        {qwen3_omni::talkerRunnerDeclaration(), &qwen3_omni::createTalkerRunner},
        {qwen3_omni::code2WavDeclaration(), &qwen3_omni::createCode2WavStage},
        {minimax_h3::textEncoderDeclaration(), &minimax_h3::createTextEncoderStage},
        {minimax_h3::denoiserDeclaration(), &minimax_h3::createDenoiserStage},
        {minimax_h3::audioDecoderDeclaration(), &minimax_h3::createAudioDecoderStage},
        {minimax_h3::videoDecoderDeclaration(), &minimax_h3::createVideoDecoderStage},
    };
    return sRunners;
}

} // namespace multiStage
} // namespace rt
} // namespace anet_edge_lm
