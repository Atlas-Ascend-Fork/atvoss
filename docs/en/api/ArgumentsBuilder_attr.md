# ArgumentsBuilder::attr

## Description

User-side attribute object construction method, which allows the user to pass in some attribute parameters on the host side. The attribute parameters passed in here are currently used in the computation process of scheduleConfig. Attributes use key-value pairs.

## Header File

[/include/utils/arguments/arguments.h](../../../include/utils/arguments/arguments.h)

## Prototype

```Cpp
struct ArgumentsBuilder {
    template<typename Key, typename Value>
    constexpr auto attr(Key key, Value value) const
}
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
    <td>Key</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Attribute key type, instantiated based on the type of the actual parameter key passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>Value</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Attribute value type, instantiated based on the type of the actual parameter value passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>key</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>Key</td>
    <td>Attribute key passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>value</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>Value</td>
    <td>Attribute value passed in by the user.</td>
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
    <td>ArgumentsBuilderImpl</td>
    <td>Returns the parameter builder object.</td>
  </tr>
</tbody>
</table>

## Constraints

NA

## Examples

```Cpp
template <typename InputDtype, typename OutputDtype>
struct AddSubConfig {
    struct AddSubCompute {
        template <template <typename> class Tensor>
        __host_aicore__ constexpr auto Compute() const
        {
            auto in1 = Atvoss::PlaceHolder<1, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto in2 = Atvoss::PlaceHolder<2, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto in3 = Atvoss::PlaceHolder<3, InputDtype, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<4, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();
            return (out = in1 + in2 - in3);
        };
    };

    using ArchTag = Atvoss::Arch::DAV_3510;
    using BlockOp = Atvoss::Ele::BlockBuilder<AddSubCompute, ArchTag>;
    using KernelOp = Atvoss::Ele::KernelBuilder<BlockOp>;
    using DeviceOp = Atvoss::DeviceAdapter<KernelOp>;
};

template <typename InputDtype, typename OutputDtype>
static void Run() {
    /* ACL init and stream create */
    ...

    Atvoss::Tensor<InputDtype> in1(deviceIn1, {{3, 4, 0, 0, 0, 0, 0, 0}}, 2);
    Atvoss::Tensor<InputDtype> in2(deviceIn2, {{3, 4, 0, 0, 0, 0, 0, 0}}, 2);
    InputDtype in3 = 5.0;
    Atvoss::Tensor<OutputDtype> out(deviceOut, {{3, 4, 0, 0, 0, 0, 0, 0}}, 2);

    // 🔥🔥🔥 Usage example 🔥🔥🔥
    auto arguments = Atvoss::ArgumentsBuilder{}.inputOutput(in1, in2, in3, out).attr("dim", 5).build();
    // 🔥🔥🔥 Usage example 🔥🔥🔥

    using DeviceOp = typename AddSubConfig<InputDtype, OutputDtype>::DeviceOp;
    DeviceOp deviceOp;
    deviceOp.Run(arguments, stream);
}

int main(int argc, char const* argv[]) {
    Run<float, float>();
    return 0;
}
```
