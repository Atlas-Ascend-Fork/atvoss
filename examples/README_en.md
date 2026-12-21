# Overview

English | [简体中文](README.md)

This document describes the typical development cases provided by ATVOSS. These samples cover key scenarios such as basic expression building, multi-DAG scheduling, and complex operator cascading, helping you quickly master the core programming model and optimization capabilities of ATVOSS. In addition, ATVOSS supports seamless integration with the PyTorch framework, facilitating deployment and verification in mainstream deep learning ecosystems.

# Sample Introduction

| Sample                    | Description                                                                       | Operator Invocation Mode   |
|------------------------|--------------------------------------------------------------------------|----------|
| [abs](./abs)           | Demonstrates the most basic expression development method  | Direct kernel invocation |
| [muls](./muls)         | Demonstrates operator development involving multiple DAG features | Direct kernel invocation |
| [rms_norm](./rms_norm) | Demonstrates operator development with expression cascading | Direct kernel invocation |

ATVOSS supports integration with the PyTorch framework. For details, see the [README](./python_extension/README_en.md) .
