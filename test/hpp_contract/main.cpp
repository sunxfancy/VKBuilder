// Vulkan-Hpp's dispatcher declarations and RAII assertions must see the same
// configuration, even when another header re-includes cassert between them.
#if defined(VKB_TEST_RAII_FIRST)
#include <vulkan/vulkan_raii.hpp>
#include "vkbuilder.hpp"
#else
#include <cassert>
#include <vulkan/vulkan_raii.hpp>
#include "vkbuilder.hpp"
#endif
#include <cassert>

#if defined(VKB_TEST_DEBUG) && defined(NDEBUG)
#error "VKBuilder changed the caller's Debug configuration"
#elif !defined(VKB_TEST_DEBUG) && !defined(NDEBUG)
#error "VKBuilder changed the caller's Release configuration"
#endif

int main() {
    int callerAssertions = 0;
    int vulkanAssertions = 0;
    assert(++callerAssertions == 1);
    VULKAN_HPP_ASSERT(++vulkanAssertions == 1);
#if defined(VKB_TEST_DEBUG)
    return callerAssertions == 1 && vulkanAssertions == 1 ? 0 : 1;
#else
    return callerAssertions == 0 && vulkanAssertions == 0 ? 0 : 1;
#endif
}
