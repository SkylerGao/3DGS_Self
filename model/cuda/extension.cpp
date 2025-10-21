#include <stdio.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <torch/torch.h>
// 包含下面需要链接函数的头文件
#include "python_port.h"

// Python 绑定接口
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("init_geo_memory", &init_geo_memory_CUDA);
    m.def("process_geo_memory", &process_geo_memory_CUDA);    
    m.def("init_img_memory", &init_img_memory_CUDA);
    m.def("init_bin_memory", &init_bin_memory_CUDA);
    m.def("generate_sort_keys_for_tiles", &generate_sort_keys_for_tiles_CUDA);
    m.def("sort_tiles_for_render_gs", &sort_tiles_for_render_gs_CUDA);
    m.def("generate_gs_idx_for_render", &generate_gs_idx_for_render_CUDA);
    m.def("trans_rgb_from_shs", &trans_rgb_from_shs_CUDA);
    m.def("render_images_FW", &render_images_FW_CUDA);

    // m.def("render_images_BW", &render_images_BW_CUDA);

    // m.def("test_func", &test_func);
    
}
