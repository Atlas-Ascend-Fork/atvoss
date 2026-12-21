# Operator Development Guide

This guide uses the `muls` (matrix-scalar multiplication) operator as an example to describe the complete process of developing a custom operator in the Atvoss framework. Through this example, you will learn how to implement a binary operator.

## 1. Operator Requirements

### 1.1 Function Description

The `muls` operator implements **matrix-scalar multiplication**, multiplying each element of the input matrix by a scalar value.

Mathematical expression:
$$
Y = X \times scalar
$$

Where:

- $X$: input matrix, with any number of dimensions
- $scalar$: scalar multiplier
- $Y$: output matrix, with the same shape as the input matrix

### 1.2 Supported Data Types

| x input type | scalar input type| Output type |
|---------|---------|------|
| float | float| float |
| half | half | half |

## 2. Design Specifications

### 2.1 Core Components

| Component | Type | Description |
|------|------|------|
| `MulsCompute` | Struct | Computation logic |
| `TileShape` | Shape<32> | Tile size |
| `blockPolicy` | DefaultBlockPolicy | Default tile policy |
| `kernelPolicy` | DefaultKernelPolicy | Default kernel segmentation policy |

### 2.2 Expression Definition

```cpp
out = in * scalar
```

## 3. Writing Core Code Logic

### 3.1 Importing Header Files

```cpp
#include "kernel_operator.h"    // Required. Definitions of underlying AscendC APIs.
#include "atvoss.h"             // Required. Atvoss framework header file.
#include "example_common.h"     // Optional. Common sample utilities, including ACL initialization, memory management, and other common code.
```

### 3.2 Configuration Struct Definition

It is recommended that all operator definition-related configurations be defined in a struct for subsequent instantiation.

```cpp
// Define the TileShape parameter configuration.
static constexpr int32_t WIDTH = 32;

// Operator configuration struct
template <typename TensorDtype, typename ScalarDtype>
struct MulsConfig {
    using TileShape = Atvoss::Shape<WIDTH>;

    // ...
};
```

#### 3.2.1 Compute Struct

Add the Compute definition to MulsConfig.
The `Compute()` API must comply with the following fixed format:

```cpp
struct MulsCompute {
    template <template <typename> class Tensor>
    __host_aicore__ constexpr auto Compute() const
    {
        // 1. Define input and output parameter descriptions.
        auto in = Atvoss::PlaceHolder<1, Tensor<TensorDtype>, Atvoss::ParamUsage::IN>();
        auto scalar = Atvoss::PlaceHolder<2, ScalarDtype, Atvoss::ParamUsage::IN>();
        auto out = Atvoss::PlaceHolder<3, Tensor<TensorDtype>, Atvoss::ParamUsage::OUT>();
        // 2. Return the computation expression.
        return (out = in * scalar);
    };
};
```

**API description**:

- Define input and output parameters first
- Then define the computation expression based on the inputs and outputs
- Separate multiple computing steps with commas

For more operator APIs, see [API](../api/README.md#table_Operator)

### 3.2.2 Policy Configuration

Add the policy configuration to MulsConfig.

```cpp
// Block-level policy: specifies the tile shape.
static constexpr Atvoss::Ele::DefaultBlockPolicy<TileShape> blockPolicy{TileShape{}};
// Kernel policy: uses uniform segmentation.
static constexpr Atvoss::Ele::DefaultKernelPolicy kernelPolicy{Atvoss::Ele::DefaultSegmentPolicy::UniformSegment};
// Specify the target architecture.
using ArchTag = Atvoss::Arch::DAV_3510;
```

### 3.2.3 Operator Op Definition

Add the operator Op definition to MulsConfig.

```cpp
// Define BlockOp.
using BlockOp = Atvoss::Ele::BlockBuilder<
    MulsCompute,
    ArchTag,
    blockPolicy,
    Atvoss::Ele::DefaultBlockConfig,
    Atvoss::Ele::DefaultBlockSchedule>;
// Define KernelOp.
using KernelOp = Atvoss::Ele::KernelBuilder<
    BlockOp,
    kernelPolicy,
    Atvoss::Ele::DefaultKernelConfig,
    Atvoss::Ele::DefaultKernelSchedule>;
// Define DeviceOp.
using DeviceOp = Atvoss::DeviceAdapter<KernelOp>;
```

### 3.3 Runtime Execution Logic

```cpp
template <typename TensorDtype, typename ScalarDtype>
static void ProcessMuls(std::vector<TensorDtype>& hostInput, ScalarDtype scalar, std::vector<TensorDtype>& hostOutput, const std::vector<int>& shape)
{
    // Step 1: ACL initialization
    CHECK_ACL_RET(aclInit(nullptr));
    auto finalizeGuard = ReleaseSource([]() { aclFinalize(); });

    // Step 2: Set the device.
    const int32_t deviceId = 0;
    CHECK_ACL_RET(aclrtSetDevice(deviceId));
    auto deviceResetGuard = ReleaseSource([deviceId]() { aclrtResetDevice(deviceId); });

    // Step 3: Create a context.
    aclrtContext context = nullptr;
    CHECK_ACL_RET(aclrtCreateContext(&context, deviceId));
    auto contextDestroyGuard = ReleaseSource([context]() { aclrtDestroyContext(context); });

    // Step 4: Create a stream.
    aclrtStream stream = nullptr;
    CHECK_ACL_RET(aclrtCreateStream(&stream));
    auto streamDestroyGuard = ReleaseSource([stream]() { aclrtDestroyStream(stream); });

    // Step 5: Prepare data.
    const size_t shapeSize = std::accumulate(shape.begin(), shape.end(),
                                             size_t{1}, std::multiplies<>{});
    const size_t inputSize = shapeSize * sizeof(TensorDtype);
    const size_t outputSize = inputSize;

    // Step 6: Allocate device memory.
    void* rawInput = nullptr;
    CHECK_ACL_RET(aclrtMalloc(&rawInput, inputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    auto inputFreeGuard = ReleaseSource([rawInput]() { aclrtFree(rawInput); });
    TensorDtype* deviceInput = static_cast<TensorDtype*>(rawInput);

    void* rawOutput = nullptr;
    CHECK_ACL_RET(aclrtMalloc(&rawOutput, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));
    auto outputFreeGuard = ReleaseSource([rawOutput]() { aclrtFree(rawOutput); });
    ScalarDtype* deviceOutput = static_cast<ScalarDtype*>(rawOutput);

    // Step 7: Copy data from Host to Device.
    CHECK_ACL_RET(aclrtMemcpy(deviceInput, inputSize, hostInput.data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Step 8: Construct tensors and run the operator.
    uint64_t shapeArray[8] = {0};
    std::copy(shape.begin(), shape.end(), shapeArray);
    Atvoss::Tensor<TensorDtype> in(deviceInput, shapeArray, shape.size());
    Atvoss::Tensor<ScalarDtype> out(deviceOutput, shapeArray, shape.size());

    auto arguments = Atvoss::ArgumentsBuilder{}.inputOutput(in, scalar, out).build();

    // Select the operator based on the input type.
    if constexpr (std::is_same_v<TensorDtype, ScalarDtype>) {
        using DeviceOp = typename MulsConfig<TensorDtype, ScalarDtype>::DeviceOp;
        DeviceOp deviceOp;
        deviceOp.Run(arguments, stream);
    } else {
        static_assert("The data types of x and scalar must be the same.");
    }

    // Step 9: Synchronize and copy the results back.
    CHECK_ACL_RET(aclrtSynchronizeStream(stream));
    CHECK_ACL_RET(aclrtMemcpy(hostOutput.data(), outputSize, deviceOutput, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));
}
```

### 3.4 Main Function

```cpp
int main(int argc, char const* argv[])
{
    std::cout << "Start muls" << std::endl;

    // Define input data.
    const std::vector<int> shape = {32, 32};
    std::vector<float> hostInput(shape[0] * shape[1], 3.0f);
    std::vector<float> hostOutput(shape[0] * shape[1]);
    float scalar = 3.0f;

    // Call the template function.
    ProcessMuls<float, float>(hostInput, scalar, hostOutput, shape);

    // Verify the results.
    std::vector<float> golden(shape[0] * shape[1], 9.0f);
    if (!VerifyResults(golden, hostOutput)) {
        std::cout << "Accuracy verification failed." << std::endl;
    } else {
        std::cout << "Accuracy verification passed." << std::endl;
    }
    return 0;
}
```

## 4. Writing the CMake File

**File location**: `CMakeLists.txt`

```cmake

cmake_minimum_required(VERSION 3.16)
project(test_muls)
# Configure the paths based on your environment.
set(ATVOSS_INCLUDE_DIRS /mnt/workspace/gitCode/cann/atvoss/include)
set(ASCEND_DIR /home/developer/Ascend/cann-9.0.0)
set(ASCEND_INCLUDE_DIRS ${ASCEND_DIR}/include)
set(ATVOSS_EXAMPLES_COMMON_SOURCE_DIR /mnt/workspace/gitCode/cann/atvoss/examples/common)

set(NPU_ARCH dav-3510)

set(INCLUDE_DIRECTORIES
    ${ASCEND_INCLUDE_DIRS}
    ${ATVOSS_INCLUDE_DIRS}
    ${ATVOSS_EXAMPLES_COMMON_SOURCE_DIR}
)

set(LINK_DIRECTORIES
    ${ASCEND_DIR}/lib64
)

set(LINK_LIBRARIES
    ascendcl
    platform
    register
    tiling_api
    runtime
)

set(COMPILE_OPTIONS
    -O3
    -fdiagnostics-color=always
    -w
)

set(BISHENG ${ASCEND_DIR}/bin/bisheng)

unset(CMAKE_CXX_FLAGS)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_COMPILER ${BISHENG})
set(CMAKE_CXX_COMPILER ${BISHENG})
set(CMAKE_LINKER ${BISHENG})

set(COMPILE_FLAGS "--npu-arch=${NPU_ARCH} -xasc ")

set_source_files_properties(
    test_muls.cpp PROPERTIES
    LANGUAGE CXX
    COMPILE_FLAGS "${COMPILE_FLAGS}"
)

add_executable(test_muls test_muls.cpp)

set_target_properties(test_muls PROPERTIES
    LINK_DEPENDS_NO_SHARED ON
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(test_muls PRIVATE ${COMPILE_OPTIONS})
target_include_directories(test_muls PRIVATE ${INCLUDE_DIRECTORIES})
target_link_directories(test_muls PRIVATE ${LINK_DIRECTORIES})
target_link_libraries(test_muls PRIVATE ${LINK_LIBRARIES})
```

## 5. Compilation and Execution

### 5.1 Environment Preparation

Ensure that the following environment variables have been set:

```bash
# Installed in the default path, using the root user as an example (for non-root users, replace /usr/local with ${HOME}).
source /usr/local/Ascend/cann/set_env.sh
# Installed in a specified path
source ${install_path}/cann/set_env.sh
```

### 5.2 Compilation Commands

```bash
# Compile the muls operator.
mkdir build && cd build && cmake .. && make
```

### 5.3 Compilation Output

After successful compilation, the executable file is located at:

```text
build/test_muls
```

### 5.4 Execution Commands

```bash
# Run the operator case.
./build/test_muls
```

## 6. Viewing Output Results

### 6.1 Normal Output

```text
Start muls
Accuracy verification passed.
```

## 7. Related Documentation

For the ATVOSS API reference, see [API](../api/README.md#table_ATVOSS)
For the operator API reference, see [API](../api/README.md#table_Operator)
