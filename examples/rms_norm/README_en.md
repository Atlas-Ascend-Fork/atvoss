# RmsNorm Operator Sample

English | [简体中文](README.md)

## Overview

Sample overview: This sample describes how to use ATVOSS to implement the single RmsNorm operator and complete function verification.

- Operator function: The RmsNorm operator is a normalization operation commonly used in large models. Compared with the LayerNorm operator, it removes the mean-subtraction part.
- Invocation mode: direct kernel invocation

## Applicable Products

- Ascend 950PR/Ascend 950DT
- Ascend 350

## Operator Description

- Mathematical formula of the operator:
  $$
  \operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2}
  $$

- Operator specification:

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>in1</td>
      <td>Input</td>
      <td>Indicates the input for normalization, that is, `x` in the formula.</td>
      <td>float</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>in2</td>
      <td>Input</td>
      <td>Indicates the scaling factor (weight) for normalization, that is, `g` in the formula.</td>
      <td>float</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Indicates the final normalized output, that is, `RmsNorm(x)` in the formula.</td>
      <td>float</td>
      <td>ND</td>
    </tr>
  </tbody></table>
Specification description:

- Currently, only two-dimensional input is supported.
- The total input shape (M, N) must meet the following requirements:
    - M < 8160, N <= 7168
    - N must be 32-element aligned
- The shape (m, n) of a tile block must meet n = N and m * n <= 7168.
- Currently, only the float type is supported.

## Directory Structure

| File                    | Description               |
|------------------------|------------------|
| [rms_norm.cpp](./rms_norm.cpp) | Code implementation of the RmsNorm sample operator |
| [CMakeLists.txt](./CMakeLists.txt) | Compilation and build file of the RmsNorm sample operator |
| [README.md](./README_en.md) | Documentation of the RmsNorm sample operator |

## Compiling and Running the RmsNorm Sample Operator

- Compilation
Run the following command in the root directory of the code repository:

```bash
bash scripts/build.sh -DSOC=ascend950 rms_norm
```

- Running
Run the following command in the code repository directory:

```bash
output/bin/rms_norm --help // View help
output/bin/rms_norm --shape=16,32 // Run the sample
```
