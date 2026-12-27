# VKBuilder

**English** | [简体中文](README.zh-CN.md)

VKBuilder provides fluent C++ builders for Vulkan objects. Start with defaults for common rendering configurations, then override individual settings as needed. Instance and device wrappers carry related handles through the API, reducing repeated arguments. The interfaces express object dependencies so the compiler can catch incompatible calls, and templates reduce boilerplate.

## Optional VMA support

Define `VKB_ENABLE_VMA` before including `vkbuilder.hpp` and add the directory containing `vma/vk_mem_alloc.h` to your include path. Attach an allocator owned by your application to the logical device:

```cpp
auto device = physicalDevice.createDevice().build();
device.attachVmaAllocator(allocator);
```

Buffers created through `GenericBuffer` on this device use VMA for allocation, mapping, flushing, invalidation, and deallocation. A null allocator selects the native Vulkan path. The allocator must outlive the resources that use it. Compile the VMA implementation in exactly one translation unit.

## Usage

The following example shows how the instance, device, swapchain, render pass, and pipeline fit together.

```cpp
#define VKB_IMPL
#include "vkbuilder.hpp"

class Render {
public:
  void init(void *window) {

    // Configure the instance, validation layers, and debug messenger.
    vkb::InstanceBuilder builder;
    inst = builder.require_api_version(1, 0)
                  .request_validation_layers()   // validate correctness
                  .use_default_debug_messenger() // use DebugUtilsMessage
                  .build();

    // Create the window surface.
    auto surface = (VkSurfaceKHR)create_surface_glfw(inst.instance, window);

    // Select a physical device that supports the surface.
    vkb::PhysicalDeviceSelector selector{inst};

    auto phys = selector.set_surface(surface)
            .set_minimum_version(1, 0) // require a vulkan 1.0 capable device
            .select();

    vkb::DeviceBuilder device_builder{phys};

    // Build the logical device.
    // automatically propagate needed data from instance & physical device
    device = device_builder.build();

    create_swapchain();
    create_pipeline();
  }

  void create_swapchain() {
    // Create the replacement swapchain.
    vkb::SwapchainBuilder swapchain_builder{device};
    auto swap_ret = swapchain_builder.set_old_swapchain(swapchain).build();
    swapchain.destroy();
    swapchain = swap_ret;
  }

  void create_pipeline() {
    // Create the render pass.
    vkb::RenderPassBuilder renderpass_builder{device};
    renderpass = renderpass_builder
            .addPresentAttachment(swapchain.image_format, vk::AttachmentLoadOp::eClear)
            .addSubpass(vkb::SubpassBuilder()
              .addAttachmentRef(0, vk::ImageLayout::eColorAttachmentOptimal))
            .addDependency(VK_SUBPASS_EXTERNAL, 0)
            .build();

    auto vert_code = readFile("vert.spv");
    auto frag_code = readFile("frag.spv");

    // Create the graphics pipeline.
    vkb::PipelineBuilder pipeline_builder{device, swapchain};
    pipeline = pipeline_builder
        .useClassicPipeline(vert_code, frag_code)
        .setVertexInputState(
          vkb::VertexInputStateBuilder()  // Read the input layout from Vertex.
            .addInputBinding<Vertex>()
            .addAttributeDescription<Vertex>()
        )
        .build(renderpass);

    vkb::PresentBuilder present_builder{device, swapchain};
    present = present_builder.build(renderpass);

    initVertex();
  }

  vkb::Instance inst;
  vkb::Device device;
  vkb::Swapchain swapchain;

  vk::RenderPass renderpass;
  vk::Pipeline pipeline;

  vkb::Present present;

  std::vector<Vertex> v;
  vkb::HostVertexBuffer buffer;
};

Render render;

void onRender() {
  render.render();
}

void initVulkan(void *window) {
  render.init(window);
}

int main() {
  GLFW_Window window;
  window.createWindow();
  initVulkan(window.getWindow());
  window.mainLoop();
  return 0;
}
```

Define `getBindingDescription` and `getAttributeDescription` on your vertex type to describe its memory layout to the pipeline builder.

```cpp

  struct Vertex {
    glm::vec2 pos;
    glm::vec3 color;

    static vk::VertexInputBindingDescription
    getBindingDescription(uint32_t binding) {
      vk::VertexInputBindingDescription bindingDescription{};
      bindingDescription.binding = binding;
      bindingDescription.stride = sizeof(Vertex);
      bindingDescription.inputRate = vk::VertexInputRate::eVertex;
      return bindingDescription;
    }
    static std::vector<vk::VertexInputAttributeDescription>
    getAttributeDescription(uint32_t binding) {
      std::vector<vk::VertexInputAttributeDescription> attrs = {
        vk::VertexInputAttributeDescription(0, binding, vk::Format::eR32G32Sfloat, offsetof(Vertex, pos)),
        vk::VertexInputAttributeDescription(1, binding, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, color))
      };
      return attrs;
    }
  };

  void initVertex() {
    v.resize(3);
    v[0].pos = {0, 0.5}; v[0].color = {1,0,0};
    v[1].pos = {-0.5, -0.5}; v[1].color = {0,1,0};
    v[2].pos = {0.5, -0.5}; v[2].color = {0,0,1};

    // create Vertex buffer
    buffer.allocate<Vertex>(device, v);
  }
```

Record the draw commands and present the frame:

```cpp
  void render() {
    present.begin();
    present.beginRenderPass(renderpass);

    vk::DeviceSize offset(0);
    auto& cb = present.getCurrentCommandBuffer();
    cb.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
    cb.bindVertexBuffers(0, 1, buffer, &offset);
    cb.draw(3, 1, 0, 0);

    present.endRenderPass();
    present.end();
    present.drawFrame();
  }
```

## FrameGraph

Since version 0.3, the optional `vkb::FrameGraph` extension is available by including `vkbuilder/framegraph.hpp`. Declare which resources each pass reads and writes. The graph derives pass order and parallel recording groups, generates and merges barriers, and caches render passes, framebuffers, and command buffers for reuse.

```cpp
vkb::FrameGraph graph{&device, 2};
auto scene = graph.createTexture("sceneColor", texDesc);
graph.markOutput(scene);

graph.addPass("gbuffer")
    .colorAttachment(scene, vkb::AttachmentOp::clearColor(0, 0, 0, 1))
    .sample(white)
    .record([](vkb::FrameGraphPassContext &ctx) {
        auto &cb = ctx.commandBuffer();
        // ... draw ...
    });
graph.addPass("compose")
    .sample(scene)
    .record([](vkb::FrameGraphPassContext &ctx) { /* ... */ });

graph.compile();
graph.execute();   // acquire -> record -> submit -> present
```

See the [FrameGraph design](docs/framegraph.md) for dependency handling, barrier merging, parallel recording, threading requirements, and limitations. Build the GPU-independent logic tests in `test/framegraph/` with `cmake --build <build> --target framegraph_test`.

## Shader resource binding checks

See [shader binding validation](docs/shader-bindings.md) for optional SPIR-V reflection, cross-stage and layout checks, and checked descriptor writes (C++17).

## License

VKBuilder is licensed under the [MIT License](LICENSE).
