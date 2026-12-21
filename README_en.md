# ATVOSS

English | [简体中文](README.md)

## 🔥Latest News

- [2025/11] The ATVOSS project was initially released.

## 🚀Overview

ATVOSS (Ascend C Templates for Vector Operator Subroutines) is a Vector operator template library built on [Ascend C](https://hiascend.com/cann/ascend-c). It provides a minimalist, efficient, high-performance, and highly extensible programming approach for fused Vector operators on Ascend hardware.

## 🔍Directory Structure

The ATVOSS code directory structure is as follows:

```text
├── cmake                               # Build directory of the project
├── CMakeLists.txt                      # Build configuration file
├── docs                                # Project documentation
├── examples                            # ATVOSS samples
├── include                             # Common header files of the project
├── scripts                             # Project scripts
├── tests                               # UT/ST test projects
├── README.md
```

## ⚡️Quick Start

To quickly try the project, see [Quick Start](./docs/quick_start_en.md) for a simple tutorial covering environment setup, compilation and execution, and local verification.

- [Environment Preparation](./docs/quick_start_en.md#environment-preparation): Before installing software packages, set up the basic environment, including third-party dependencies. After the basic environment is ready, install the community edition CANN software package and configure environment variables.
- [Source Code Download](./docs/quick_start_en.md#source-code-download): Download the source code of this project.
- [Compile and Run](./docs/quick_start_en.md#compile-and-run): After the environment is ready, modify the source code and compile it into executable files.
- [UT Test (Optional)](./docs/quick_start_en.md#ut-test-optional): Use the build.sh script in the project root directory to run UT cases for quick function verification.
- [ST Test (Optional)](./docs/quick_start_en.md#st-test-optional): Use the build.sh script in the project root directory to run ST cases for quick function verification.

## 📖Documentation

| Document | Description |
|------|------|
|[Quick Start](./docs/quick_start_en.md)|A simple tutorial for quickly trying the project.|
|[Developer Guide](./docs/en/tutorials/developer_guide.md)|A tutorial on operator development with ATVOSS.|
|[Layered Design](./docs/summary_en.md)|Describes the ATVOSS layered model.|

## 📝Related Information

- [Contributing Guide](CONTRIBUTING_en.md)
- [Security Statement](SECURITY_en.md)
- [License](LICENSE)
