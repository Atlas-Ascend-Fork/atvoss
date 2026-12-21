# Cast

## Description

Data type conversion operation.

## Header File

[/include/operators/math_expression.h](../../../include/operators/math_expression.h)

## Prototype

```Cpp
template<CastMode castMode, typename R, typename T>
struct OpCast : UnaryOp<T, typename ReplaceTensorType<typename T::TensorType, R>::Type>

template<CastMode castMode = CastMode::CAST_ROUND, typename R, typename T>
__host_aicore__ constexpr auto Cast(Expression<T> lhs)

template<CastMode castMode = CastMode::CAST_ROUND, typename R, typename T>
__host_aicore__ constexpr auto Cast(T &&lhs)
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
    <td>castMode</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Mode supported by the Cast operation.</td>
    <td>CastMode::CAST_ROUND</td>
  </tr>
  <tr>
    <td>R</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Target data type of the Cast operation.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>T</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Original data type of the Cast operation.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>lhs</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Cast operand. When the type is Expression&lt;T&gt;, it is a tensor. When the type is T, it is a scalar.</td>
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
    <td>Expression&lt;OpCast&lt;castMode, R, T&gt;&gt;</td>
    <td>Returns an OpCast expression.</td>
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
            return (out = Cast<CastMode::CAST_ROUND, OutputDtype>(in));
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
            return (out = Cast<CastMode::CAST_ROUND, OutputDtype>(scalar));
            // 🔥🔥🔥 Usage example 🔥🔥🔥
        };
    };
};
```
