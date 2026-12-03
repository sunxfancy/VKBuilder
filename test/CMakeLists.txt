option(VKB_BUILD_WINDOW_TESTS "Build the interactive GLFW example" ON)
if(VKB_BUILD_WINDOW_TESTS)
if (WIN32) 
    set(GLFW_FOLDER "win32")
    set(SYS_LIB "")
endif()
if (APPLE)
    set(GLFW_FOLDER "macOS")
    find_library(COCOA_LIBRARY Cocoa)
    find_library(IOKIT_LIBRARY IOKit)
    set(SYS_LIB dl ${COCOA_LIBRARY} ${IOKIT_LIBRARY})
endif()
if(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
    set(GLFW_FOLDER "linux")
    set(SYS_LIB X11 dl)
    set(LINK_OPT -pthread)
endif()


add_spirv_shader(vertex ${CMAKE_CURRENT_SOURCE_DIR}/shader/vert.glsl vert.spv)
add_spirv_shader(fragment ${CMAKE_CURRENT_SOURCE_DIR}/shader/frag.glsl frag.spv)

add_custom_target(shaders ALL DEPENDS vert.spv frag.spv)

## path configuration
include_directories(include ${Vulkan_INCLUDE_DIRS})
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/lib/${GLFW_FOLDER})

file(GLOB_RECURSE source_files ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
list(FILTER source_files EXCLUDE REGEX "/framegraph/")
list(FILTER source_files EXCLUDE REGEX "/bindings/")
list(FILTER source_files EXCLUDE REGEX "/image_view/")
list(FILTER source_files EXCLUDE REGEX "/hpp_contract/")
list(FILTER source_files EXCLUDE REGEX "/vma_compile\\.cpp$")
add_executable(vbktest ${source_files})
target_link_libraries(vbktest ${Vulkan_LIBRARY} glfw3 ${SYS_LIB})
target_link_options(vbktest PRIVATE ${LINK_OPT})

endif()

# Compile-only API-shape coverage for the optional VMA integration. Keeping
# this out of vbktest also prevents mixing VKB_ENABLE_VMA and non-VMA Device
# layouts in one executable.
add_library(vkb_vma_compile OBJECT vma_compile.cpp)
target_include_directories(vkb_vma_compile PRIVATE include ${Vulkan_INCLUDE_DIRS})

# Headless frame-graph unit tests (no window, no GPU required).
add_subdirectory(framegraph)

add_subdirectory(bindings)

# GPU regression target is explicit, so CPU-only test runs never silently skip it.
add_executable(image_view_test image_view/main.cpp)
target_include_directories(image_view_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${Vulkan_INCLUDE_DIRS})
target_link_libraries(image_view_test ${Vulkan_LIBRARY})

# Both configurations and include orders must preserve the caller's assertions.
foreach(mode IN ITEMS debug release)
    foreach(order IN ITEMS builder_first raii_first)
        set(contract vkb_hpp_${mode}_${order})
        add_executable(${contract} hpp_contract/main.cpp)
        target_link_libraries(${contract} PRIVATE ${Vulkan_LIBRARY})
        target_compile_definitions(${contract} PRIVATE VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1)
        if(mode STREQUAL "debug")
            if(MSVC)
                target_compile_options(${contract} PRIVATE /UNDEBUG)
            else()
                target_compile_options(${contract} PRIVATE -UNDEBUG)
            endif()
            target_compile_definitions(${contract} PRIVATE VKB_TEST_DEBUG=1)
        else()
            target_compile_definitions(${contract} PRIVATE NDEBUG)
        endif()
        if(order STREQUAL "raii_first")
            target_compile_definitions(${contract} PRIVATE VKB_TEST_RAII_FIRST=1)
        endif()
        add_test(NAME ${contract} COMMAND ${contract})
    endforeach()
endforeach()
