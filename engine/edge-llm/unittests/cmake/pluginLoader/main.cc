#include <anet_edge_llm/common/trtUtils.h>

int main()
{
    return anet_edge_llm::loadAnetEdgeLlmPluginLib() ? 0 : 1;
}
