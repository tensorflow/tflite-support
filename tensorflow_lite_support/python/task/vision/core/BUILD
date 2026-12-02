# Placeholder: load py_library

package(
    default_visibility = ["//tensorflow_lite_support:users"],
    licenses = ["notice"],  # Apache 2.0
)

py_library(
    name = "color_space_type",
    srcs = ["color_space_type.py"],
    type_checking = True,
)

py_library(
    name = "tensor_image",
    srcs = ["tensor_image.py"],
    type_checking = True,
    deps = [
        ":color_space_type",
        # build rule placeholder: numpy dep,
        "//tensorflow_lite_support/python/task/vision/core/pybinds:image_utils",
    ],
)
