#include <anet_edge_lm/common/trtUtils.h>

int main()
{
    return anet_edge_lm::loadAnetEdgeLmPluginLib() ? 0 : 1;
}
