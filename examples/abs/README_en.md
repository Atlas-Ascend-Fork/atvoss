# Abs Operator Sample

English | [简体中文](README.md)

## Overview

Sample overview: This sample describes how to use ATVOSS to implement the single Abs operator and complete function verification.

- Abs operator function: implements the absolute value operation on a tensor

## Operator Description

- Mathematical formula of the operator:
  $$
  \operatorname{Abs}(in)= {|in|}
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
      <td>float</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Output tensor after the Abs operation.</td>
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
| [abs.cpp](./abs.cpp) | Code implementation of the Abs sample operator |
| [CMakeLists.txt](./CMakeLists.txt) | Compilation and build file of the Abs sample operator |
| [README.md](./README_en.md) | Documentation of the Abs sample operator |

## Compiling and Running the Abs Sample Operator

- Compilation
Run the following command in the root directory of the code repository:

```bash
bash scripts/build.sh -DSOC=ascend950 abs
```

- Running
Run the following command in the code repository directory:

```bash
output/bin/abs --help // View help
output/bin/abs --shape=16,32 // Run the sample
```
