# Exp

## Description

Exponential operation with the natural constant e as the base.

## Header File

[/include/operators/math_expression.h](../../../include/operators/math_expression.h)

## Prototype

```Cpp
template<typename T>
struct OpExp : UnaryOp<T>

template<typename T>
__host_aicore__ constexpr auto Exp(Expression<T> lhs)

template<typename T>
__host_aicore__ constexpr auto Exp(T &&lhs)
```

## Parameters

<table style="undefined;table-layout: fixed; width: 1300px"><colgroup>
<col style="width: 150px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 600px">
<col style="width: 200px">
</colgroup>
<thead>
  <tr>
    <th>Parameter</th>
    <th>Parameter Type</th>
    <th>Input/Output</th>
    <th>Data Type</th>
    <th>Description</th>
    <th>Default Value</th>
  </tr></thead>
<tbody>
  <tr>
    <td>T</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Data type of the Exp operand.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>lhs</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Left operand of Exp. When the type is Expression&lt;T&gt;, it is a tensor. When the type is T, it is a scalar.</td>
    <td>NA</td>
  </tr>
</tbody>
</table>

## Return Value

<table style="undefined;table-layout: fixed; width: 1200px"><colgroup>
<col style="width: 200px">
<col style="width: 1000px">
</colgroup>
<thead>
  <tr>
    <th>Return Value Type</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>Expression&lt;OpExp&lt;T&gt;&gt;</td>
    <td>Returns an OpExp expression.</td>
  </tr>
</tbody>
</table>

## Constraints

NA

## Examples

```Cpp
template <typename InputDtype, typename OutputDtype>
struct Config {
    struct Compute {
        template <template <typename> class Tensor>
        __host_aicore__ constexpr auto Compute() const
        {
            auto in = Atvoss::PlaceHolder<1, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<2, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();

            // 🔥🔥🔥 Usage example 🔥🔥🔥
            return (out = Exp(in));
            // 🔥🔥🔥 Usage example 🔥🔥🔥
        };
    };
};

template <typename InputDtype, typename OutputDtype>
struct Config {
    struct Compute {
        template <template <typename> class Tensor>
        __host_aicore__ constexpr auto Compute() const
        {
            auto scalar = Atvoss::PlaceHolder<1, InputDtype, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<2, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();

            // 🔥🔥🔥 Usage example 🔥🔥🔥
            return (out = Exp(scalar));
            // 🔥🔥🔥 Usage example 🔥🔥🔥
        };
    };
};
```
