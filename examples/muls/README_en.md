# Muls Operator Sample

English | [简体中文](README.md)

## Overview

Sample overview: This sample describes how to use ATVOSS to implement the single Muls operator and complete function verification. It focuses on the computation process of selecting different Compute expressions based on different user input information.

- Muls operator function: implements the multiplication of a tensor and a scalar

## Operator Description

- Mathematical formula of the operator:
  $$
  \operatorname{Muls}(in, scalar)= {in * scalar}
  $$

- Operator parameters:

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
      <th>Input/Output</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>in</td>
      <td>Input</td>
      <td>Tensor input in the formula.</td>
      <td>float, int32_t</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>Input</td>
      <td>Scalar input in the formula.</td>
      <td>float</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Output tensor after the Muls operation.</td>
      <td>float</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Applicable Products

- Ascend 950PR/Ascend 950DT
- Ascend 350

## Directory Structure

| File                    | Description               |
|------------------------|------------------|
| [muls.cpp](./muls.cpp) | Code implementation of the Muls sample operator |
| [CMakeLists.txt](./CMakeLists.txt) | Compilation and build file of the Muls sample operator |
| [README.md](./README_en.md) | Documentation of the Muls sample operator |

## Compiling and Running the Muls Sample Operator

- Compilation
Run the following command in the root directory of the code repository:

```bash
bash scripts/build.sh -DSOC=ascend950 muls
```

- Running
Run the following command in the code repository directory:

```bash
output/bin/muls --help // View help
output/bin/muls --shape=16,32 // Run the sample
```
