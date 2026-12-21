# Mul

## Description

Multiplication. It supports tensor \* tensor, tensor \* scalar, and scalar \* tensor.

## Header File

[/include/operators/math_expression.h](../../../include/operators/math_expression.h)

## Prototype

```Cpp
template<typename T, typename U>
struct OpMul : BinaryOp<T, U>

template<typename T, typename U>
__host_aicore__ constexpr auto operator*(Expression<T> lhs, Expression<U> rhs)

template<typename T, typename U>
__host_aicore__ constexpr auto operator*(Expression<T> lhs, U &&rhs)

template<typename T, typename U>
__host_aicore__ constexpr auto operator*(T &&lhs, Expression<U> rhs)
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
    <td>Data type of the left operand of multiplication.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>U</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Data type of the right operand of multiplication.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>lhs</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Left operand of multiplication. When the type is Expression&lt;T&gt;, it is a tensor. When the type is T, it is a scalar.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>rhs</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Right operand of multiplication. When the type is Expression&lt;U&gt;, it is a tensor. When the type is U, it is a scalar.</td>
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
    <td>Expression&lt;OpMul&lt;T, U&gt;&gt;</td>
    <td>Returns an OpMul expression.</td>
  </tr>
</tbody>
</table>

## Constraints

Broadcast is not supported.

## Examples

```Cpp
template <typename InputDtype, typename OutputDtype>
struct Config {
    struct Compute {
        template <template <typename> class Tensor>
        __host_aicore__ constexpr auto Compute() const
        {
            auto in1 = Atvoss::PlaceHolder<1, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto in2 = Atvoss::PlaceHolder<2, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<3, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();

            // 🔥🔥🔥 Usage example 🔥🔥🔥
            return (out = in1 * in2);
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
            auto in = Atvoss::PlaceHolder<1, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto scalar = Atvoss::PlaceHolder<2, InputDtype, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<3, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();

            // 🔥🔥🔥 Usage example 🔥🔥🔥
            return (out = in * scalar);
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
            auto in = Atvoss::PlaceHolder<1, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto scalar = Atvoss::PlaceHolder<2, InputDtype, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<3, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();

            // 🔥🔥🔥 Usage example 🔥🔥🔥
            return (out = scalar * in);
            // 🔥🔥🔥 Usage example 🔥🔥🔥
        };
    };
};
```
