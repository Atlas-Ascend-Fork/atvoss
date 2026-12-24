# ATVOSS Project Overview

## Table of Contents

- [1. ATVOSS Introduction](#atvoss-introduction)
- [2. Core Architecture](#core-architecture)
- [3. Core Features](#core-features)
- [4. Application Scenarios](#application-scenarios)
- [5. Hardware Support](#hardware-support)
- [5. Related Documentation](#related-documentation)

---

## ATVOSS Introduction

ATVOSS provides a unified programming model for multi-core parallel Vector computing on Ascend AI processors. By encapsulating the underlying APIs of Ascend C and complex tiling computation, it greatly reduces the complexity of operator development, enabling you to describe computation logic in a declarative way and efficiently develop Vector operators.

## Core Architecture

ATVOSS uses a layered architecture design, consisting of five layers from top to bottom. Each layer has clear responsibilities, and the level of abstraction decreases gradually:

| Layer | Responsibility | Main Functions |
|------|------|----------|
| **Device layer** | General entry for calls from the host side | Parameter validation, ACL resource management, host-device data management, splitting computation, workspace management, and kernel calls |
| **Kernel layer** | General entry of kernel functions | Task decomposition among multiple cores and block scheduling control |
| **Block layer** | Single-core task decomposition | Decomposes tasks into multiple tile blocks and controls data movement/computation pipeline orchestration |
| **Tile layer** | Ascend C encapsulation | Encapsulates basic APIs and provides data movement and computing capabilities for large tile blocks |
| **Basic layer** | Basic operations | Uses basic Ascend C APIs to complete data movement and computation |

<br><img src="./images/architecture_en.png" width="50%" style="margin: 20px 0;"><br>

With this layered architecture, you can focus on describing computation logic without paying attention to underlying hardware details and parallel scheduling policies.

### Device Layer

The Device layer is the top layer of ATVOSS and provides complete APIs for interacting with the host side. Main responsibilities include:

- Parameter validation and legitimacy check
- ACL resource initialization and release
- Host and device memory management
- Computing task splitting and scheduling
- Kernel function calls and synchronization

You usually use Device layer functions through DeviceAdapter without directly handling underlying details.

### Kernel Layer

The Kernel layer is responsible for task scheduling of multi-core parallel computing. Main responsibilities include:

- Analyzing the parallelism of computing tasks
- Decomposing tasks onto multiple AI Cores
- Controlling block execution policies (uniform segmentation and dynamic load balancing)
- Coordinating data dependencies between cores

The core component is `KernelBuilder<BlockOp>`. KernelPolicy configures parameters such as the number of cores and the segmentation policy, and KernelSchedule implements different parallel scheduling policies.

### Block Layer

The Block layer processes computation of multiple tile blocks within a single core. Main responsibilities include:

- Decomposing tasks into tile blocks
- Orchestrating the pipeline of data movement and computation
- Managing TPipe (transmission pipe) and double buffers
- Optimizing data locality and computing efficiency

The core component is `BlockBuilder<Compute>`. BlockPolicy configures the memory usage limit and tile shape of a single core, and scheduling is implemented through BlockSchedule.

### Tile Layer

The Tile layer encapsulates the basic APIs of Ascend C and provides a higher level of abstraction. Main responsibilities include:

- Providing data movement APIs such as VecIn and VecOut
- Encapsulating computing operations such as Add, Mul, and Sqrt
- Supporting reduction and broadcast operations such as ReduceSum and Broadcast
- Automatically handling data type conversion and precision issues

The core components are various Assign functions (such as AddAssign and SqrtAssign). You mainly describe computation logic through Tile layer APIs without directly operating the underlying APIs of Ascend C.

### Basic Layer

The Basic layer directly uses basic Ascend C APIs and is the underlying support of the entire architecture. Although you do not usually use this layer directly, it guarantees the flexibility and performance ceiling of ATVOSS.

## Core Features

### Minimalist Programming

ATVOSS uses the expression template technology and encapsulates computation expression templates, enabling concise Vector computation expressions. You can describe complex operator computation logic with only a few lines of code, greatly reducing the amount of code and development time. For example, implementing the RMSNorm operator requires only input/output placeholders and a computation expression.

```cpp
// Tile block splitting configuration
using TileShape = Atvoss::Shape<1, 32>;

template <typename T1, typename T2, typename T3>
struct RmsNormConfig {
    using DtypeV1 = T1;
    using DtypeV2 = T2;
    using DtypeV3 = T3;
    struct RmsNormCompute {
        template <template <typename> class Tensor>
        __host_aicore__ constexpr auto Compute() const
        {
            auto in1 = Atvoss::PlaceHolder<1, Tensor<DtypeV1>, Atvoss::ParamUsage::IN>();
            auto in2 = Atvoss::PlaceHolder<2, Tensor<DtypeV2>, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<3, Tensor<DtypeV3>, Atvoss::ParamUsage::OUT>();
            auto _1 = Atvoss::ReduceSum<Atvoss::Pattern::AR>(in1 * in1);
            auto _2 = Atvoss::Broadcast<Atvoss::Pattern::AB>(_1);
            auto _3 = in1 / Atvoss::Sqrt(Atvoss::Divs<WIDTH>(_2));
            return out = in2 * _3;
        }
    };
};
```

### Efficient Performance

ATVOSS supports compile-time optimization. Expression templates build a typed abstract syntax tree at compile time, achieving zero runtime overhead. You can flexibly configure block policies, kernel policies, and tile shapes based on actual scenarios to achieve optimal performance.

```cpp
// Configure the block policy.
static constexpr Atvoss::Ele::DefaultBlockPolicy<TileShape> blockPolicy {
    TileShape{}
};
// Configure the kernel policy.
static constexpr Atvoss::Ele::DefaultKernelPolicy kernelPolicy {
    Atvoss::Ele::DefaultSegmentPolicy::UniformSegment
};
```

### High Extensibility

ATVOSS uses template design and supports free combination and extension. You can easily customize operators, broadcast modes, reduction operations, and more to meet diverse operator requirements.

## Application Scenarios

ATVOSS applies to the following scenarios:

- **Vector operator development**: scenarios where you need to develop **element-wise computing** operators on Ascend hardware, such as mathematical operations, type conversion, and activation functions.
- **Rapid prototyping**: scenarios where you need to quickly implement and verify operator prototypes. ATVOSS provides a concise programming approach to accelerate development.

### Hardware Support

- **Ascend 950PR/Ascend 950DT**
- **Ascend 350**

### Software Dependencies

- **CANN version**: 8.5.0 or later
- **Compiler**: GCC 7.3.0 or later
- **Build tool**: CMake 3.16.0 or later
- **Python**: 3.7.0 or later (3.10 or earlier recommended)

### System Requirements

- **Operating system**: mainstream Linux distributions (such as Ubuntu and CentOS)
- **Architecture**: x86_64 and aarch64
- **Driver**: NPU driver and firmware of the corresponding model must be installed

ATVOSS is continuously updated to support more Ascend hardware models. To obtain the latest support information, follow the project release notes.

## Related Documentation

- [Directory Structure](./directory_structure_en.md) - Directory structure
- [Developer Guide](./en/tutorials/developer_guide.md) - Detailed development process
- [API Documentation](./en/api/README.md) - API documentation
