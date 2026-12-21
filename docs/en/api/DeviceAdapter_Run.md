# DeviceAdapter::Run

## Description

Main running API of the device adaptation layer, which is responsible for parsing parameters on the host side and preparing the data structure objects of input parameters on the device side.

## Header File

[/include/elewise/device/device_adapter.h](../../../include/elewise/device/device_adapter.h)

## Prototype

```Cpp
template <typename KernelOp>
class DeviceAdapter{
    template <typename Args>
    int64_t Run(const Args& arguments, aclrtStream stream = nullptr)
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
    <td>Args</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>User input parameter list. The type is instantiated based on the parameters passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>arguments</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>Args</td>
    <td>Parameter list passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>stream</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>aclrtStream</td>
    <td>Stream object created by the user.</td>
    <td>nullptr</td>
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
    <td>int64_t</td>
    <td>Result of the device layer execution. 0: success, -1: failure.</td>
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

    auto arguments = Atvoss::ArgumentsBuilder{}.inputOutput(in1, in2, in3, out).attr("dim", 5).build();

    using DeviceOp = typename AddSubConfig<InputDtype, OutputDtype>::DeviceOp;
    DeviceOp deviceOp;

    // 🔥🔥🔥 Usage example 🔥🔥🔥
    deviceOp.Run(arguments, stream);
    // 🔥🔥🔥 Usage example 🔥🔥🔥
}

int main(int argc, char const* argv[]) {
    Run<float, float>();
    return 0;
}
```
