# PyTorch Invocation

English | [简体中文](README.md)

## Introduction

This document demonstrates how to develop custom NPU operators based on **ATVOSS** and the [PyTorch Extension](https://docs.pytorch.org/tutorials/extension.html) mechanism, and seamlessly integrate them into PyTorch APIs for you to invoke directly.

---

## Environment Preparation

Before you start, ensure that the following preparation is complete:

1. **Basic environment setup**
   See the [Environment Deployment Guide](../../docs/quick_start_en.md) to install Ascend CANN, drivers, and the development toolchain.

2. **PyTorch dependencies**
   Install compatible PyTorch and torch_npu packages. The version requirements are as follows:
   - `torch >= 2.6.0`
   - [`torch_npu`](https://gitcode.com/Ascend/pytorch/releases) of the corresponding version

---

## Installing ATVOSS

Go to the python_extension directory and complete the installation:

```sh
cd examples/python_extension
```

### 1. Installing Python Dependencies

```sh
python3 -m pip install -r requirements.txt
```

### 2. Building a Wheel Package

```sh
# -n: use the current environment (non-isolated build).
python3 -m build --wheel -n
# On Ascend 350, specify NPU_ARCH=ascend350 (default: ascend950).
NPU_ARCH=ascend350 python3 -m build --wheel -n
```

After the build succeeds, the wheel file is generated in the `dist/` directory, named in the following format:
`ascend_ops-1.0.0-${python_version}-abi3-${arch}.whl`

Where:

- `${python_version}`: Python version identifier (for example, `cp38` indicates Python 3.8)
- `${arch}`: CPU architecture (for example, `x86_64` or `aarch64`)

### 3. Installing the Extension Package

```sh
python3 -m pip install dist/*.whl --force-reinstall --no-deps
```

> **Note**: `--no-deps` prevents reinstalling dependencies that are already satisfied; `--force-reinstall` ensures that the old version is overwritten.

### 4. (Optional) Cleaning the Compilation Cache

If you need to rebuild, clean the historical build artifacts first:

```sh
python setup.py clean
```

---

After completing the preceding steps, you can invoke the custom NPU operators provided by ATVOSS in Python through `import ascend_ops`.

Currently available operators: [torch.abs](./csrc/abs/ascend950/abs.cpp) (Ascend 950 and Ascend 350 share the DAV_3510 implementation).

## Operator Invocation

After the installation is complete, you can use the NPU operators just like regular PyTorch operations. The following uses the abs operator as an example.

```python
import torch
import torch_npu
import ascend_ops

a = torch.randn(2, 3, dtype=torch.float32)
a_npu = a.npu()
result_npu = torch.ops.ascend_ops.abs(a_npu)
```

## Development Guide: Adding an Operator

To implement a new operator (such as `abs`), you only need to provide a C++ implementation.

1. First, create a folder named after the operator `abs` in the csrc directory, and then create a subfolder `ascend950` in this folder, named after the SoC you are developing for. Ascend 350 and Ascend 950 share the DAV_3510 architecture; if no separate `ascend350` directory is provided, the `ascend950` directory is reused automatically.

2. Create a `CMakeLists.txt` file in the SoC directory.

    ```text
    add_sources("--npu-arch=dav-3510")
    ```

    Here, `dav-3510` is the compilation parameter corresponding to the ascend950/ascend350 chip. For how to obtain the parameters, see the [NpuArch Description and Usage Guide](https://gitcode.com/cann/ops-math/wiki/NpuArch%E8%AF%B4%E6%98%8E%E5%92%8C%E4%BD%BF%E7%94%A8%E6%8C%87%E5%AF%BC.md).

3. Create an `abs.cpp` file in the SoC directory (using the operator name as the file name is recommended). This file contains all modules required for developing an AI Core operator.
    - Operator schema registration

    ```cpp
    // Register the operator's schema
    TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
    {
        m.def("abs(Tensor x) -> Tensor");
    }
    ```

    - Operator meta function implementation and registration

    ```cpp
    // Meta function implementation of Abs
    torch::Tensor abs_meta(const torch::Tensor &x)
    {
        auto y = torch::empty_like(x);
        return y;
    }

    // Register the Meta implementation
    TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
    {
        m.impl("abs", abs_meta);
    }
    ```

    - Operator kernel implementation (Ascend C)

    ```cpp
    template <typename T>
    struct AbsConfig {
        // Operator kernel implementation
    };
    ```

    - Operator NPU invocation implementation and registration

    ```cpp
    torch::Tensor abs_npu(const torch::Tensor &x)
    {
        auto y = abs_meta(x);
        uint64_t shape[2] = {};
        std::copy(x.sizes().begin(), x.sizes().end(), shape);

        Atvoss::Tensor<float> t1(x.data_ptr<float>(), shape);
        Atvoss::Tensor<float> t2(y.data_ptr<float>(), shape);

        auto arguments = Atvoss::ArgumentsBuilder{}
                             .inputOutput(t1, t2)
                             .build();
        using Config = AbsConfig<float>;
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        Config::DeviceOp deviceOp;
        deviceOp.Run(arguments, stream);
        return y;
    }

    // Register the NPU implementation
    TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
    {
        m.impl("abs", abs_npu);
    }
    ```

    For the specific code, see [abs.cpp](./csrc/abs/ascend950/abs.cpp)

4. Refer to [Installation Steps](#installing-atvoss) to rebuild and install the wheel package.
5. To test the operator API using pytest, refer to the implementation of [test_abs.py](tests/abs/test_abs.py);
