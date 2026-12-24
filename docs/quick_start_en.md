# ATVOSS Development Quick Start

## Introduction

ATVOSS (Ascend C Templates for Vector Operator Subroutines) is a Vector operator template library built on [Ascend C](https://hiascend.com/cann/ascend-c). It provides a minimalist, efficient, high-performance, and highly extensible programming approach for fused Vector operators on Ascend hardware.

Environment setup is generally divided into the following scenarios. Select one based on your needs:

- Compilation: In the scenario where you only compile but do not run this project, install only the prerequisites and the CANN toolkit package.
- Running: In the scenario of running this project (compile-and-run or run-only), in addition to the prerequisites and the CANN toolkit package, install the driver and firmware as well as the CANN ops package.

## Environment Preparation

### System Requirements

ATVOSS supports source code compilation. Before compiling the source code, ensure that the following basic dependencies, NPU driver, and firmware are installed.

1. **Installing dependencies**

   The dependencies used for compiling the source code of this project are as follows. Pay attention to the version requirements.

   - python >= 3.7.0 (version <= 3.10 recommended)
   - gcc >= 7.3.0
   - cmake >= 3.16.0
   - pigz (optional; if installed, it speeds up packaging. Version >= 2.4 recommended)
   - dos2unix
   - gawk
   - make
   - googletest (required only when running UT. Version [release-1.11.0](https://github.com/google/googletest/releases/tag/release-1.11.0) recommended)

2. **Installing the driver and firmware (required in the running scenario)**

   The driver and firmware must be installed when operators are run. If you only compile operators, skip this step.

   Click [this download link](https://www.hiascend.com/hardware/firmware-drivers/community) and obtain the corresponding `Ascend-hdk-<chip_type>-npu-driver_<version>_linux-<arch>.run` and `Ascend-hdk-<chip_type>-npu-firmware_<version>.run` packages based on your product model and environment architecture.

   For the installation procedure, see "Installation Guide > Installing NPU Drivers and Firmware" in the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware).

## Environment Preparation

- **Supported products**
    - Ascend 950PR/Ascend 950DT
    - Ascend 350

### Manually Installing CANN Packages

#### 1. Downloading the software package

Click [this download link](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/), select the directory corresponding to the latest release date, and obtain ```Ascend-cann-toolkit_${cann_version}_linux-${arch}.run``` based on your product model and environment architecture.

#### 2. Installing the software package

1. **Installing the community CANN toolkit package**

    ```bash
    # Ensure that the permissions of the installation directory are at least 755.
    # Ensure that the software package have executable permissions.
    chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run
    # Installation command
    ./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --install --force --install-path=${install_path}
    ```

    - \$\{cann\_version\}: indicates the version number of the CANN package.
    - \$\{arch\}: indicates the CPU architecture, such as aarch64 or x86_64.
    - \$\{install\_path\}: indicates the specified installation path. By default, the package is installed in the `/usr/local/Ascend` directory.

## Environment Verification

After the CANN package is installed or you enter a Docker container, verify that the environment and driver are working properly.

- **Checking NPU devices** (skip this step for simulation):

    ```bash
    # Run npu-smi. If the device information is properly displayed, the driver is working properly.
    npu-smi info
    ```

- **Checking the CANN installation**:

    ```bash
    # View the CANN Toolkit version information (for non-root users, replace /usr/local with ${HOME}).
    cat /usr/local/Ascend/cann/opp/version.info
    ```

## Configuring Environment Variables

Select the appropriate command as needed to make the environment variables take effect.

```bash
# Installed in the default path, using the root user as an example (for non-root users, replace /usr/local with ${HOME}).
source /usr/local/Ascend/cann/set_env.sh
# Installed in a specified path
source ${install_path}/cann/set_env.sh
```

## Source Code Download

```bash
# Download the project source code.
git clone -b master git@gitcode.com:cann/atvoss.git
```

> [!NOTE] Note
> When using the SSH protocol on the gitcode platform, generate an SSH public key locally for cloning, pushing, and other operations.

## Compile and Run

After developing custom operators with ATVOSS, you can verify operator functions by directly invoking single operators. This repository provides some operator implementations and their calling samples. For details, see the samples in the [examples](../examples) directory.

1. Build an example
   The ATVOSS repository provides one-click build of examples. You can specify a single example to build (for example, build the case in the examples/rms_norm directory).

    ```bash
    bash scripts/build.sh -DSOC=ascend950 rms_norm
    ```

2. Run a single sample (requires a Device environment)
   After the build is complete, the `output/bin/rms_norm` executable file is generated.

    ```bash
    ./output/bin/rms_norm --shape=512,3
    ```

3. Run in simulation (no Device environment required)
    Use cannsim to run the simulation. Write the preceding execution script into a shell script you create, for example, run.sh.

    ```shell
    # run.sh
    ./output/bin/rms_norm --shape=512,3
    ```

    Add executable permissions to the created run.sh, and then run it with the simulation command cannsim.

    ```bash
    chmod +x run.sh
    cannsim record ./run.sh -s Ascend950 --gen-report
    ```

    After the execution is complete, a result folder named cannsim_xxx is generated in the current directory.

If the following information is displayed, the operator runs successfully and the accuracy verification passes. For more detailed case execution procedures, see the [sample introduction](../examples/README_en.md).

```bash
Accuracy verification passed.
```

## UT Test (Optional)

1. Build and run host_ut

    ```bash
    bash scripts/build.sh -DSOC=ascend950 --host_ut
    ```

    After the build is complete, host_ut runs directly and the UT execution result is displayed.

## ST Test (Optional)

1. Build st

    ```bash
    bash scripts/build.sh -DSOC=ascend950 --st ${st_case_name}
    ```

2. Run st

    ```bash
    cannsim record ./output/bin/${st_case_name} -s Ascend950 --gen-report
    ```

## Related Documentation

- [Project Overview](./summary_en.md) - Project overview
- [Directory Structure](./directory_structure_en.md) - Directory structure
- [Developer Guide](./en/tutorials/developer_guide.md) - Detailed development process
- [API Documentation](./en/api/README.md) - API documentation
