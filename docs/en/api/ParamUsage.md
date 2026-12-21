# ParamUsage

## Description

Used to specify the data flow direction of a parameter. The parameter here refers to struct Param.

## Header File

[/include/expression/expr_template.h](../../../include/expression/expr_template.h)

## Data Structure

```Cpp
enum class ParamUsage {
    IN,
    OUT,
    IN_OUT,
}
```

## Data Structure Members

<table style="undefined;table-layout: fixed; width: 1600px"><colgroup>
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 1000px">
<col style="width: 200px">
</colgroup>
<thead>
  <tr>
    <th>Member</th>
    <th>Type</th>
    <th>Description</th>
    <th>Default Value</th>
  </tr></thead>
<tbody>
  <tr>
    <td>IN</td>
    <td>NA</td>
    <td>Input</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>OUT</td>
    <td>NA</td>
    <td>Output</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>IN_OUT</td>
    <td>NA</td>
    <td>Input & output</td>
    <td>NA</td>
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
            // 🔥🔥🔥 Usage example 🔥🔥🔥
            auto in1 = Atvoss::PlaceHolder<1, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto in2 = Atvoss::PlaceHolder<2, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto in3 = Atvoss::PlaceHolder<3, InputDtype, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<4, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();
            // 🔥🔥🔥 Usage example 🔥🔥🔥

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
    deviceOp.Run(arguments, stream);
}

int main(int argc, char const* argv[]) {
    Run<float, float>();
    return 0;
}
```
