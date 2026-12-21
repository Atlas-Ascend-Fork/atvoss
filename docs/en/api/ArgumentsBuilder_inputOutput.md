# ArgumentsBuilder::inputOutput

## Description

User-side input/output object construction method, which allows the user to pass in input/output tensors and some attribute parameters on the host side. The parameter list in the function parameters corresponds exactly in sequence to the parameter list in the Compute expression, and the two are used together.

## Header File

[/include/utils/arguments/arguments.h](../../../include/utils/arguments/arguments.h)

## Prototype

```Cpp
struct ArgumentsBuilder {
    template<typename... InitialInputOutput>
    constexpr auto inputOutput(InitialInputOutput&... inputOutput) const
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
    <td>InitialInputOutput</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Variadic parameter list type. Each parameter type must be Tensor or a non-pointer scalar. The type is instantiated based on the parameter list passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>inputOutput</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>InitialInputOutput</td>
    <td>Parameter list passed in by the user.</td>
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
    auto arguments = Atvoss::ArgumentsBuilder{}.inputOutput(in1, in2, in3, out).build();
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
