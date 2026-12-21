# BinaryOp

## Description

Binary operator, the base class of all binary operators.

## Header File

[/include/expression/expr_template.h](../../../include/expression/expr_template.h)

## Prototype

```Cpp
template <typename T, typename U, typename R = typename std::decay_t<T>::RetType>
struct BinaryOp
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
    <td>Type of the first operand.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>U</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Type of the second operand.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>R</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Type of the result returned by the binary operator.</td>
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
    <td>BinaryOp</td>
    <td>Returns a binary operator object.</td>
  </tr>
</tbody>
</table>

## Constraints

NA

## Examples

```Cpp
template<typename T, typename U>
    // 🔥🔥🔥 Usage example 🔥🔥🔥
    struct OpAdd : BinaryOp<T, U> {
    // 🔥🔥🔥 Usage example 🔥🔥🔥
        OpAdd() = default;
        constexpr OpAdd(T t, U u) : BinaryOp<T, U>(t, u) {}
    };
```
