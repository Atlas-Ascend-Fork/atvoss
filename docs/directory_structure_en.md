# Atvoss Project Directory Structure

## Project Overview

Atvoss is a high-performance deep learning operator development framework based on AscendC. It provides declarative operator definition and automatic code generation capabilities.

## Root Directory Structure

```text
atvoss/
├── CMakeLists.txt           # Top-level CMake build configuration
├── README.md                # Project documentation
├── version.info             # Version information
├── docs/                    # Project documentation directory
├── examples/                # Sample code directory
├── include/                 # Header file directory (core framework)
├── scripts/                 # Build script directory
└── tests/                   # Test code directory
```

## include/ Core Header File Directory

```text
include/
├── atvoss.h                 # Main entry header file
│
├── common/                  # Common utilities and type definitions
│   ├── arch.h               # Software architecture platform definition
│   ├── platform_info.h      # Compilation information
│   └── type_def.h           # Type definitions
│
├── expression/              # Expression system
│   └── expr_template.h      # Expression templates (DeclareUnaryOp/DeclareBinaryOp macro definitions)
│
├── evaluator/               # Evaluator system
│   └── eval_base.h          # Evaluator base class and API definitions
│
├── operators/               # Operator definitions and implementations
│   ├── math_expression.h   # Mathematical expression declarations (Sqrt/Exp/Abs and more)
│   ├── tensor_expression.h # Tensor expression definitions
│   └── tile_shape.h         # Tiling shape configuration
│
├── elewise/                 # Element-wise operation templates
│   ├── block/               # Block layer implementation
│   │   ├── builder.h        # Block builder
│   │   └── schedule.h       # Block scheduler
│   ├── kernel/              # Kernel layer implementation
│   │   ├── builder.h        # Kernel builder
│   │   └── schedule.h       # Kernel scheduler
│   ├── device/              # Device layer implementation
│   │   └── device_adapter.h # Device adapter
│   └── tile/                # Tile layer implementation
│       └── tile_evaluate.h  # Tile evaluator
│
├── graph/                   # Computing graph system
│   ├── buffer.h             # Buffer management
│   ├── dag.h                # DAG implementation
│   └── expr_linearizer.h   # Expression linearization
│
└── utils/                   # Utility functions
    ├── tensor.h              # Tensor utilities
    ├── utility.h             # General utilities
    └── log.h                 # Logging utilities
    ...
```

## examples/ Sample Code Directory

```text
examples/
├── CMakeLists.txt            # Overall build configuration for samples
├── README.md                 # Sample usage instructions
├── common/                   # Common sample code
│   └── example_common.h     # Common sample functions
│
├── muls/                     # Muls scalar multiplication sample
│   ├── muls.cpp              # Muls operator implementation
│   └── CMakeLists.txt        # Build configuration
│
├── abs/                      # Abs absolute value sample
└── python_extension/         # Python extension sample
    ├── CMakeLists.txt
    ├── setup.py
    └── csrc/
        └── extension.cpp
```

## docs/ Documentation Directory

```text
docs/
├── quick_start.md            # Quick start guide
├── summary.md                # Project overview
├── directory_structure.md    # Project directory structure
├── zh/                       # Chinese documentation directory
│   ├── api/                  # API documentation directory
│   ├── tutorials/            # Tutorials
│   │   └── developer_guide.md # Operator development guide
├── en/                       # English documentation directory, with the same structure as zh/
└── images/                   # Document figures
```

## tests/ Test Directory

```text
tests/
├── CMakeLists.txt            # Test build configuration
│
├── st/                       # System tests
│   ├── CMakeLists.txt
│   ├── test_op_*.cpp         # Operator tests
│   ├── test_compute_*.cpp     # Computation tests
│   └── test_tile_*.cpp       # Tile tests
│
└── ut/                       # Unit tests
    ├── host/                 # Host tests
    │   ├── test_arguments.cpp
    │   └── test_expr_linearizer.cpp
    ├── builtin_kernel/       # Built-in kernel tests
    └── compile_perf/         # Compilation performance tests
```

## scripts/ Build Script Directory

```text
scripts/
└── build.sh                  # Main build script
                             # Supported parameter: -DSOC=<arch>
                             # Example: ./scripts/build.sh -DSOC=ascend950 sin
```

## Related Documentation

- [Project Overview](./summary_en.md) - Project overview
- [Quick Start](./quick_start_en.md) - Quick start
- [Developer Guide](./en/tutorials/developer_guide.md) - Detailed development process
- [API Documentation](./en/api/README.md) - API documentation
